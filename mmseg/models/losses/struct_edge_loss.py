import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import LOSSES


def _as_label(label):
    if label.dim() == 4:
        label = label[:, 0]
    return label.long()


def label_to_edge(label, ignore_index=255, edge_radius=2):
    label = _as_label(label)
    valid = label.ne(ignore_index)
    edge = torch.zeros_like(label, dtype=torch.bool)
    shifts = ((1, 0), (-1, 0), (0, 1), (0, -1),
              (1, 1), (1, -1), (-1, 1), (-1, -1))
    for dy, dx in shifts:
        shifted = torch.roll(label, shifts=(dy, dx), dims=(1, 2))
        shifted_valid = torch.roll(valid, shifts=(dy, dx), dims=(1, 2))
        if dy > 0:
            shifted_valid[:, :dy, :] = False
        elif dy < 0:
            shifted_valid[:, dy:, :] = False
        if dx > 0:
            shifted_valid[:, :, :dx] = False
        elif dx < 0:
            shifted_valid[:, :, dx:] = False
        edge |= valid & shifted_valid & label.ne(shifted)

    edge = edge.float().unsqueeze(1)
    if edge_radius > 0:
        kernel_size = edge_radius * 2 + 1
        edge = F.max_pool2d(
            edge, kernel_size=kernel_size, stride=1, padding=edge_radius)
    return edge


def resize_weight(weight, size):
    if weight is None:
        return None
    if weight.dim() == 3:
        weight = weight.unsqueeze(1)
    if weight.shape[-2:] != size:
        weight = F.interpolate(weight.float(), size=size, mode='nearest')
    return weight.float()


def prob_to_edge(logits, eps=1e-6):
    prob = torch.softmax(logits, dim=1)
    sobel_x = logits.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = logits.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    sobel_x = sobel_x.view(1, 1, 3, 3).repeat(prob.shape[1], 1, 1, 1)
    sobel_y = sobel_y.view(1, 1, 3, 3).repeat(prob.shape[1], 1, 1, 1)
    gx = F.conv2d(prob, sobel_x, padding=1, groups=prob.shape[1])
    gy = F.conv2d(prob, sobel_y, padding=1, groups=prob.shape[1])
    edge = torch.sqrt(gx.pow(2) + gy.pow(2) + eps).amax(dim=1, keepdim=True)
    norm = edge.amax(dim=(2, 3), keepdim=True).clamp_min(eps)
    return (edge / norm).clamp(0.0, 1.0)


def paper_sobel_response(value, valid=None, normalize_channels=False, eps=1e-6):
    """Channel-mean Sobel magnitude; replicate padding and zero flat response.

    Valid support is eroded by one Sobel pixel, including the outer border.
    Used by training, probes and the differentiable student edge predictor.
    """
    with torch.cuda.amp.autocast(enabled=False):
        finite = torch.isfinite(value).all(dim=1, keepdim=True)
        value = torch.nan_to_num(value.float(), nan=0., posinf=0., neginf=0.)
        if valid is None:
            valid = torch.ones_like(value[:, :1], dtype=torch.bool)
        valid = resize_weight(valid, value.shape[-2:]).bool() & finite
        if normalize_channels:
            lo = value.masked_fill(~valid, float('inf')).amin((2, 3), keepdim=True)
            hi = value.masked_fill(~valid, float('-inf')).amax((2, 3), keepdim=True)
            span = hi - lo
            value = torch.where(torch.isfinite(span) & span.gt(eps),
                                (value - lo) / span.clamp_min(eps), torch.zeros_like(value))
            value = torch.nan_to_num(value).clamp(0, 1)
        value = value * valid
        kernel = value.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        kx = kernel[None, None].repeat(value.shape[1], 1, 1, 1)
        ky = kernel.t()[None, None].repeat(value.shape[1], 1, 1, 1)
        padded = F.pad(value, (1, 1, 1, 1), mode='replicate')
        gx = F.conv2d(padded, kx, groups=value.shape[1])
        gy = F.conv2d(padded, ky, groups=value.shape[1])
        magnitude = (gx.square() + gy.square() + eps * eps).sqrt() - eps
        edge = magnitude.mean(1, keepdim=True)
        invalid = F.pad((~valid).float(), (1, 1, 1, 1), value=1.)
        interior = F.max_pool2d(invalid, 3, stride=1).eq(0)
        edge = edge * interior
        return (edge / edge.amax((2, 3), keepdim=True).clamp_min(eps)).clamp(0, 1)


def paper_edge_responses(img, probabilities, label, pair_response, valid,
                         prob_weight=.45, img_weight=.35, pair_weight=.20,
                         edge_radius=1):
    """Detached equations (23)--(27); no target GT or confidence in E_PBCR."""
    with torch.no_grad():
        if img.shape[1] != 6:
            raise ValueError('Paper PBCR E_img requires all six input channels')
        valid = valid.bool()
        label = _as_label(label).masked_fill(~valid[:, 0], 255)
        image = paper_sobel_response(img.detach(), valid, normalize_channels=True)
        probability = paper_sobel_response(probabilities.detach(), valid)
        pair = torch.nan_to_num(pair_response.detach().float()).clamp(0, 1) * valid
        fused = (prob_weight * probability + img_weight * image + pair_weight * pair).clamp(0, 1)
        candidate = label_to_edge(label, 255, edge_radius).bool() & valid
        target = fused.detach() * candidate
        return dict(E_img=image, E_prob=probability, R_pair=pair, R_edge=fused,
                    E_PBCR=target, candidate=candidate)


@LOSSES.register_module()
class StructEdgeLoss(nn.Module):
    """Structure-gated boundary detail auxiliary loss."""

    def __init__(self,
                 edge_radius=2,
                 pred_edge='sobel_prob',
                 loss_weight=1.0,
                 bce_weight=1.0,
                 ce_weight=0.3,
                 dice_weight=0.0,
                 ignore_index=255,
                 loss_name='loss_struct_edge',
                 eps=1e-6,
                 boundary_loss_mode='legacy',
                 positive_weight=0.75,
                 negative_weight=0.25,
                 negative_ring_radius=3):
        super(StructEdgeLoss, self).__init__()
        if pred_edge != 'sobel_prob':
            raise ValueError('StructEdgeLoss only supports sobel_prob.')
        self.edge_radius = edge_radius
        self.pred_edge = pred_edge
        self.loss_weight = loss_weight
        self.bce_weight = bce_weight
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        self._loss_name = loss_name
        self.eps = eps
        if boundary_loss_mode not in ('legacy', 'doris_balanced', 'paper_pbcr_soft'):
            raise ValueError('Unknown boundary_loss_mode: ' + boundary_loss_mode)
        if boundary_loss_mode == 'doris_balanced' and dice_weight != 0:
            raise ValueError('doris_balanced requires dice_weight=0')
        self.boundary_loss_mode = boundary_loss_mode
        self.positive_weight = positive_weight
        self.negative_weight = negative_weight
        self.negative_ring_radius = negative_ring_radius
        self.collect_diagnostics = False
        self.last_diagnostics = {}
        self.paper_diagnostics = []
        if boundary_loss_mode == 'paper_pbcr_soft' and (ce_weight != 0 or dice_weight != 0):
            raise ValueError('paper_pbcr_soft uses boundary BCE only')

    @property
    def loss_name(self):
        return self._loss_name

    def _doris_balanced_loss(self, pred, target, struct_edge_weight, valid_mask):
        target = _as_label(target)
        if target.shape[-2:] != pred.shape[-2:]:
            target = F.interpolate(target.unsqueeze(1).float(),
                                   size=pred.shape[-2:], mode='nearest')[:, 0].long()
        valid = target.ne(self.ignore_index).unsqueeze(1)
        if valid_mask is not None:
            valid = valid & resize_weight(valid_mask, pred.shape[-2:]).detach().gt(0)
        target_edge = label_to_edge(target, self.ignore_index,
                                    self.edge_radius).to(pred.dtype)
        positive = target_edge.gt(0) & valid
        # Three-pixel Chebyshev ring, only around valid positive boundaries.
        radius = self.negative_ring_radius
        negative = (F.max_pool2d(positive.float(), radius * 2 + 1,
                                stride=1, padding=radius).gt(0)
                    & ~target_edge.bool() & valid)
        reliability = resize_weight(struct_edge_weight, pred.shape[-2:])
        if reliability is None:
            reliability = torch.ones_like(target_edge)
        reliability = torch.nan_to_num(reliability.detach().to(pred),
                                        nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
        positive_weight = reliability * positive
        # Propagate trusted boundary weights into the local negative ring.
        # The separate support mask prevents filling invalid pixels or mix seams.
        negative_weight = F.max_pool2d(positive_weight, radius * 2 + 1,
                                       stride=1, padding=radius)
        negative_weight = negative_weight * negative
        pred_edge = prob_to_edge(pred, self.eps).clamp(self.eps, 1.0 - self.eps)
        bce = F.binary_cross_entropy(pred_edge, target_edge, reduction='none')
        # Counts (not sums of reliability) keep lambda_edge and warmup effective.
        positive_count = positive.sum().clamp_min(1).to(pred.dtype)
        negative_count = negative.sum().clamp_min(1).to(pred.dtype)
        loss_positive = (bce * positive_weight).sum() / positive_count
        loss_negative = (bce * negative_weight).sum() / negative_count
        ce = F.cross_entropy(pred, target, ignore_index=self.ignore_index,
                             reduction='none').unsqueeze(1)
        loss_ce = (ce * positive_weight).sum() / positive_count
        loss_edge_pos = self.loss_weight * self.bce_weight * self.positive_weight * loss_positive
        loss_edge_neg = self.loss_weight * self.bce_weight * self.negative_weight * loss_negative
        loss_edge_ce = self.loss_weight * self.ce_weight * loss_ce
        if self.collect_diagnostics:
            predicted = pred_edge.detach().ge(0.5)
            true_positive = (predicted & positive).sum().float()
            precision = true_positive / (predicted & (positive | negative)).sum().clamp_min(1)
            recall = true_positive / positive.sum().clamp_min(1)
            self.last_diagnostics = dict(
                pos=loss_edge_pos.detach(), neg=loss_edge_neg.detach(),
                ce=loss_edge_ce.detach(),
                precision=precision, recall=recall,
                f1=2 * precision * recall / (precision + recall).clamp_min(self.eps),
                positive_count=positive.sum().detach(),
                negative_count=negative.sum().detach())
        return loss_edge_pos + loss_edge_neg + loss_edge_ce

    def forward(self,
                pred,
                target,
                weight=None,
                struct_edge_weight=None,
                avg_factor=None,
                reduction_override=None,
                struct_edge_target=None,
                struct_edge_candidate=None,
                **kwargs):
        if self.boundary_loss_mode == 'paper_pbcr_soft':
            return self._paper_soft_loss(pred, target, struct_edge_target,
                                         struct_edge_candidate, struct_edge_weight,
                                         kwargs.get('struct_edge_valid_mask'))
        if self.boundary_loss_mode == 'doris_balanced':
            return self._doris_balanced_loss(
                pred, target, struct_edge_weight,
                kwargs.get('struct_edge_valid_mask'))
        del weight, avg_factor, reduction_override, kwargs
        target = _as_label(target)
        target_edge = label_to_edge(target, self.ignore_index,
                                    self.edge_radius).to(pred.dtype)
        pred_edge = prob_to_edge(pred, self.eps)
        if target_edge.shape[-2:] != pred_edge.shape[-2:]:
            target_edge = F.interpolate(
                target_edge, size=pred_edge.shape[-2:], mode='nearest')
            target = F.interpolate(
                target.unsqueeze(1).float(),
                size=pred_edge.shape[-2:],
                mode='nearest').squeeze(1).long()

        valid = target.ne(self.ignore_index).unsqueeze(1)
        base_edge_weight = target_edge * valid.float()
        edge_weight = base_edge_weight
        struct_edge_weight = resize_weight(struct_edge_weight,
                                           pred_edge.shape[-2:])
        if struct_edge_weight is not None:
            edge_weight = edge_weight * struct_edge_weight.to(edge_weight)
        denom = base_edge_weight.sum().clamp_min(1.0)

        bce = F.binary_cross_entropy(
            pred_edge.clamp(self.eps, 1.0 - self.eps),
            target_edge,
            reduction='none')
        loss_bce = (bce * edge_weight).sum() / denom

        loss_ce = pred.sum() * 0.0
        if self.ce_weight > 0:
            ce = F.cross_entropy(
                pred, target, ignore_index=self.ignore_index,
                reduction='none')
            ce_weight_map = edge_weight.squeeze(1)
            ce_denom = base_edge_weight.squeeze(1).sum().clamp_min(1.0)
            loss_ce = (ce * ce_weight_map).sum() / ce_denom

        loss_dice = pred.sum() * 0.0
        if self.dice_weight > 0:
            inter = (pred_edge * target_edge * edge_weight).sum()
            union = ((pred_edge + target_edge) * edge_weight).sum()
            loss_dice = 1.0 - (2.0 * inter + self.eps) / (union + self.eps)

        return self.loss_weight * (
            self.bce_weight * loss_bce + self.ce_weight * loss_ce +
            self.dice_weight * loss_dice)

    def _paper_soft_loss(self, pred, label, target, candidate, reliability, valid_mask):
        self.last_diagnostics = {}
        # In particular: source forward has no PBCR target and must be zero.
        if target is None:
            return pred.sum() * 0.
        size = pred.shape[-2:]
        target = resize_weight(target.detach(), size).clamp(0, 1)
        if candidate is None:
            raise ValueError('Soft PBCR target requires its separate candidate mask')
        candidate = resize_weight(candidate.detach(), size).bool()
        valid = _as_label(label).ne(self.ignore_index).unsqueeze(1)
        valid = resize_weight(valid, size).bool()
        if valid_mask is not None:
            valid &= resize_weight(valid_mask.detach(), size).bool()
        # The prediction Sobel must not sample ignore, padding or mix seams.
        invalid = F.pad((~valid).float(), (1, 1, 1, 1), value=1.)
        valid = valid & F.max_pool2d(invalid, 3, stride=1).eq(0)
        reliability = resize_weight(reliability, size)
        if reliability is None:
            reliability = torch.ones_like(target)
        reliability = torch.nan_to_num(reliability.detach().float(),
                                        nan=0., posinf=0., neginf=0.).clamp(0, 1)
        valid &= reliability.gt(0)
        positive = candidate & valid
        radius = self.negative_ring_radius
        negative = (F.max_pool2d(candidate.float(), 2 * radius + 1, 1, radius).bool()
                    & ~candidate & valid)
        target = target * candidate
        # A distinct autograd node lets diagnostics measure the edge branch's
        # logit gradient, excluding the semantic CE sharing the original logits.
        edge_logits = pred.float().clone()
        prediction = paper_sobel_response(edge_logits.softmax(1), valid)
        bce = F.binary_cross_entropy(prediction.clamp(self.eps, 1 - self.eps),
                                     target, reduction='none')
        pos = (bce * reliability * positive).sum() / positive.sum().clamp_min(1)
        neg = (bce * reliability * negative).sum() / negative.sum().clamp_min(1)
        result = self.loss_weight * self.bce_weight * (
            self.positive_weight * pos + self.negative_weight * neg)
        if self.collect_diagnostics:
            self.last_diagnostics = dict(positive_count=positive.sum(), negative_count=negative.sum(),
                supervised_soft_target_mean=target.mean(), effective_weight_mean=(reliability * valid).mean(),
                pos=pos.detach(), neg=neg.detach())
            self.paper_diagnostics.append(self.last_diagnostics)
            if edge_logits.requires_grad:
                diagnostics = self.last_diagnostics
                edge_logits.register_hook(lambda grad: diagnostics.update(
                    student_gradient_norm=grad.detach().float().norm()))
        return result
