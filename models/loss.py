import time

import cv2
import torch
import torch.nn as nn
from models.metrics.s3im import S3IM
from models.nerf_util import quat_mult, quat_conj, to_pure_quat
import torch.nn.functional as F


def compute_scale_and_shift(pred, target, mask=None):
    # 标量之间求解线性回归最小二乘解系数即：min||s*pred+d-target||
    # pred、target: (B, ...), (B, ...), tensor
    # 构造最小二乘：min L=∑|Aix-bi|^2, A=[pred, 1], x=[s,t]^T为求解系数,b则为[target]
    # 得A^TAx=A^Tb,求解即可
    if mask is not None:
        pred, target = pred * mask.float(), target * mask.float()
    else:
        mask = torch.ones_like(pred)
    dim = tuple(range(1, pred.dim()))
    a00 = (pred ** 2).sum(dim)
    a01 = pred.sum(dim)
    a10 = a01
    a11 = mask.float().sum(dim)

    b00 = (pred * target).sum(dim)
    b10 = target.sum(dim)
    b = torch.stack([b00, b10], dim=-1)[..., None]  # (B, 2, 1)
    # 手解线性方程组，对于Ax=b, 直接x=A^-1b, A^-1=A*/det(A)
    det = a00 * a11 - a01 * a10  # (B, )
    det = det.unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1)
    adjoint = torch.stack([a11, -a10, -a01, a00], dim=-1).reshape(pred.shape[0], 2, 2)
    valid = torch.nonzero(det.ravel())  # (n, 1), 第二维指det有多少维，标量因此为1
    valid = valid.ravel()
    x = torch.zeros_like(b)
    x[valid] = torch.bmm(adjoint[valid] / det[valid], b[valid])  # (B, 2, 1)
    return x


def get_psnr(pred, gt, mask=None):
    mse_signal = mse_loss(pred, gt, mask)
    return -10 * torch.log10(mse_signal)


def gradient_loss(prediction, target, mask=None, weight=None):
    if mask is None:
        mask = torch.ones_like(prediction)
    M = mask.float().sum()
    if weight is not None:
        mask = mask * weight

    diff = prediction - target
    diff = torch.mul(mask, diff)

    grad_x = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
    mask_x = torch.mul(mask[:, :, 1:], mask[:, :, :-1])
    grad_x = torch.mul(mask_x, grad_x)

    grad_y = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])
    mask_y = torch.mul(mask[:, 1:, :], mask[:, :-1, :])
    grad_y = torch.mul(mask_y, grad_y)

    image_loss = torch.sum(grad_x, (1, 2)) + torch.sum(grad_y, (1, 2))

    if M == 0:
        return torch.tensor(0.0, device=mask.device)
    return image_loss.sum() / M


def mse_loss(pred, gt, mask=None, weight=None):
    error = (pred - gt) ** 2  # [B,R,C]
    error = error.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if weight is not None:
        error = error * weight
    if mask is not None:
        M = mask.float().sum()
        if M == 0:
            return torch.tensor(0.0, device=mask.device)
        return (error * mask.float()).sum() / M / error.shape[-1]  # ÷C
    else:
        return error.mean()


def mse_loss_with_uncertainty(pred, gt, uncer, mask=None, weight=None):
    # mask: (B, R, 1), weight: (B, R, 1)
    error = (pred - gt) ** 2  # [B,R,C]
    error = error.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)

    res = torch.abs(pred - gt)
    KL_loss = KL_divergence(res, uncer).mean()

    if weight is not None:  # True
        error = error * weight
    if mask is not None:  # True
        M = mask.float().sum()
        if M == 0:
            return torch.tensor(0.0, device=mask.device), torch.tensor(0.0, device=mask.device)
        return (error * mask.float()).sum() / M / error.shape[-1], KL_loss  # ÷C  # 最后的输出是这句话！
    else:
        return error.mean(), torch.tensor(0.0, device=mask.device)


def l1_loss(pred, gt, mask=None, weight=None):
    # pred:(...,C), gt:(...,C), mask:(...,1), weight:(...,1)
    error = (pred - gt).abs()  # [B,R,C]
    error = error.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if weight is not None:  # uncertainty越大, normal越不可信, rgb权重越大
        # weight = torch.minimum(0.5 + uncertainty, torch.ones_like(uncertainty))
        error = error * weight
    if mask is not None:
        M = mask.float().sum()
        if M == 0:
            return torch.tensor(0.0, device=mask.device)
        return (error * mask.float()).sum() / M / error.shape[-1]
    return error.mean()


def eikonal_loss(gradients, mask=None):
    error = (gradients.norm(dim=-1, keepdim=False) - 1.0) ** 2  # [B,R,N_eik]
    error = error.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:
        M = mask.float().sum()
        if M == 0:
            return torch.tensor(0.0, device=mask.device)
        return (error * mask.float()).sum() / M / error.shape[-1]
    else:
        return error.mean()


# angelo提出的曲率loss：最小化hessian矩阵和的绝对值。
def curvature_loss(hessian, mask=None, device='cuda'):
    # hessian: (B, R, N_hessian, 3), mask: (B, R, 1)
    if hessian is None:
        return torch.tensor(0.0, device=device)
    laplacian = hessian.sum(dim=-1).abs()  # [B,R,N_hessian]
    laplacian = laplacian.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)  # [B,R,N_hessian]
    if mask is not None:
        M = mask.float().sum()
        if M == 0:
            return torch.tensor(0.0, device=mask.device)
        return (laplacian * mask.float()).sum() / M / laplacian.shape[-1]
    else:
        return laplacian.mean()


def smooth_loss(g1, g2, mask=None, weight=None):
    # g1、g2分别是场景中邻居点的sdf gradient:(B,R,N_smooth,3), mask、weight:(B,R,1)
    if g2 is None or g1 is None:
        return torch.tensor(0.0, device=mask.device)
    normals_1 = g1 / (g1.norm(2, dim=-1, keepdim=True) + 1e-7)
    normals_2 = g2 / (g2.norm(2, dim=-1, keepdim=True) + 1e-7)
    smooth_error = torch.norm(normals_1 - normals_2, dim=-1, keepdim=False)  # [B,R,N_smooth]
    smooth_error = smooth_error.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if weight is not None:
        smooth_error = smooth_error * weight
    if mask is not None:
        M = mask.float().sum()
        if M == 0:
            return torch.tensor(0.0, device=mask.device)
        return (smooth_error * mask.float()).sum() / M / smooth_error.shape[-1]
    return smooth_error.mean()


def adaptive_smooth_loss(angle, g1, g2, mask=None):
    # angle:(B,R,1), g1、g2:(B,R,N_smooth,3), mask:(B,R,1)
    w_smooth = 1 - smooth_exp_confidence(angle, beta=12.5,
                                         threshold_angle=15 / 180 * torch.pi)  # (B,R,1) smooth choice=1-biased_confidence：(12.5, 15)： [angle, 1-confidence]有[0, 0.965],[5,0.9], [15,0.5],[25,0.1]。
    return smooth_loss(g1, g2, mask=mask, weight=w_smooth)


def normal_loss(normal_pred, normal_gt, mask=None, weight=None):
    # normal_pred, normal_gt: (B, R, 3), mask: (B, R, 1), weight: (B, R, 1)
    normal_gt = torch.nn.functional.normalize(normal_gt, p=2, dim=-1)
    normal_pred = torch.nn.functional.normalize(normal_pred, p=2, dim=-1)
    l1 = torch.abs(normal_pred - normal_gt).sum(dim=-1, keepdim=True)
    cos = (1. - torch.sum(normal_pred * normal_gt, dim=-1, keepdim=True))
    l1 = l1.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    cos = cos.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if weight is not None:
        l1, cos = l1 * weight, cos * weight
    if mask is not None:
        M = mask.float().sum()
        if M == 0:
            return torch.tensor(0.0, device=mask.device), torch.tensor(0.0, device=mask.device)
        return (l1 * mask.float()).sum() / M, (cos * mask.float()).sum() / M
    return l1.mean(), cos.mean()


def depth_loss(depth_pred, depth_gt, depth_uncer, mask=None, weight=None, monocular=True, cal_grad_loss=True,
               patch_size=(32, 32)):
    # 单目/真实深度监督
    # depth_pred, depth_gt: (B, R, 1), mask: (B, R, 1)
    if monocular:  # True
        scale_shift = compute_scale_and_shift(depth_pred, depth_gt, mask=mask)  # (B, 2, 1)
        scale, shift = scale_shift[:, :1, :], scale_shift[:, 1:, :]
        depth_pred = scale * depth_pred + shift
    # loss = mse_loss(depth_pred, depth_gt, mask=mask, weight=weight)
    loss, KL_loss = mse_loss_with_uncertainty(depth_pred, depth_gt, depth_uncer, mask=mask, weight=weight)
    if cal_grad_loss:  # depth gradient loss     # True
        depth_pred = depth_pred.reshape(-1, *patch_size, 1)
        depth_gt = depth_gt.reshape(-1, *patch_size, 1)
        if mask is not None:
            mask = mask.reshape(-1, *patch_size, 1)
        if weight is not None:
            weight = weight.reshape(-1, *patch_size, 1)
        loss = loss + 0.5 * gradient_loss(depth_pred, depth_gt, mask=mask, weight=weight)  # 这个应该是不需要不确定性的
    if torch.isnan(loss):
        loss = torch.zeros_like(loss)
    if torch.isnan(KL_loss):
        KL_loss = torch.zeros_like(KL_loss)
    return loss, KL_loss


def adaptive_depth_loss(angle, depth_pred, depth_gt, depth_uncer, mask=None, monocular=True, cal_grad_loss=True,
                        patch_size=(32, 32)):
    # angle:(B,R,1), depth_pred, depth_gt: (B, R, 1), mask: (B, R, 1)
    w_depth = 1 - smooth_exp_confidence(angle, beta=12.5,
                                        threshold_angle=15 / 180 * torch.pi)  # (B,R,1) depth choice=1-biased_confidence：(25, 10)： [angle, 1-confidence]有[0, 0.99], [5,0.9], [10,0.5], [15,0.1], [20, 0.02]
    loss, KL_loss = depth_loss(depth_pred, depth_gt, depth_uncer, mask=mask, weight=w_depth, monocular=monocular,
                      cal_grad_loss=cal_grad_loss, patch_size=patch_size)
    return loss, KL_loss


# 1. n aligned with scene normal
def nb_regu_loss(quat, normal_w, mask=None):
    # quat:(B,R,4), normal:(B,R,3),  mask:(...,1)
    # both normal_w and quat are at world space
    normal_w = torch.nn.functional.normalize(normal_w, p=2, dim=-1)  # .detach() # FIXME：是否detach？实测不detach更稳定。
    half_theta = torch.acos(quat[..., :1])  # (...,1)
    n = quat[..., 1:] / (1e-7 + torch.sin(half_theta))  # (...,3)
    regu_theta = torch.abs(half_theta)
    regu_n = (1 - (normal_w * n).sum(dim=-1, keepdim=True).abs())
    regu_theta = regu_theta.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    regu_n = regu_n.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:
        M = mask.float().sum()
        if M == 0:
            return torch.tensor(0.0, device=mask.device)
        return (regu_n * mask.float()).sum() / M + (regu_theta * mask.float()).sum() / M
    return regu_n.mean() + regu_theta.mean()


# 2. n aligned with mono normal
def nb_regu_loss2(quat, normal_gt, pose, mask=None):
    # quat:(B,R,4), normal_gt:(B,R,3), pose:(B,4,4), mask:(...,1)
    # both normal_w and quat are at world space
    R_c2w = pose[:, :3, :3]
    normal_gt = torch.nn.functional.normalize(normal_gt, p=2, dim=-1)  # camera space
    normal_gt = torch.bmm(R_c2w, normal_gt.permute(0, 2, 1)).permute(0, 2, 1)  # mono normal to world space
    half_theta = torch.acos(quat[..., :1])  # (...,1)
    n = quat[..., 1:] / (1e-7 + torch.sin(half_theta))  # (...,3)
    regu_theta = torch.abs(half_theta)
    regu_n = (1 - (normal_gt * n).sum(dim=-1, keepdim=True).abs())
    regu_theta = regu_theta.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    regu_n = regu_n.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:
        M = mask.float().sum()
        if M == 0:
            return torch.tensor(0.0, device=mask.device)
        return (regu_n * mask.float()).sum() / M + (regu_theta * mask.float()).sum() / M
    return regu_n.mean() + regu_theta.mean()


# 3. directly regularize angle between normal_w and biased_normal_w
def nb_regu_loss3(quat, normal_w, mask=None):
    # normal_w:(B,R,3), biased_normal_w:(B,R,3), mask:(...,1)
    normal_w = torch.nn.functional.normalize(normal_w, p=2, dim=-1).detach()  # detach gradient
    biased_normal_w = quat_mult(quat_mult(quat, to_pure_quat(normal_w)), quat_conj(quat))[..., 1:]  # (B,R,3)
    angle = torch.acos((normal_w * biased_normal_w).sum(dim=-1, keepdim=True).clip(-1, 1))  # (B,R,1), [0,π]
    angle = angle.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:
        M = mask.float().sum()
        if M == 0:
            return torch.tensor(0.0, device=mask.device)
        return (angle * mask.float()).sum() / M
    return angle.mean()


def angle2weight(angle, re_weight_params=None):
    # angle:(B,R,1)
    def scale_shift_sigmoid_func(angle, params=None):
        beta = 25
        angle_threshold = 15 / 180 * torch.pi
        times = 2
        if params is not None:
            beta, angle_threshold, times = params
            angle_threshold = angle_threshold / 180 * torch.pi
        return 1.0 + 1 / (1 + (-beta * (angle - angle_threshold)).exp()) * times

    return scale_shift_sigmoid_func(angle, re_weight_params)  # (B,R,1)∈[1,2]


def smooth_exp_confidence(angle, beta=12.5, threshold_angle=15 / 180 * torch.pi):
    return 1 / (1 + (-beta * (angle - threshold_angle)).exp())


def angle2confidence(angle):
    def two_step_confidence(angle):
        # angle ∈ [0, π]
        two_steps = [5 / 180 * torch.pi, 30 / 180 * torch.pi]
        confidence = torch.zeros_like(angle)
        confidence[angle < two_steps[0]] = 0.
        confidence[(two_steps[0] <= angle) & (angle < two_steps[1])] = (angle[(two_steps[0] <= angle) & (
                    angle < two_steps[1])] - two_steps[0]) / (two_steps[1] - two_steps[0])
        confidence[angle >= two_steps[1]] = 1.
        return confidence
    def abrupt_exp_confidence(angle):
        beta = 100  # 抖度
        threshold_angle = 5 / 180 * torch.pi  # 认为biased threshold_angle°后wrong prior置信度极速上升
        # threshold_angle = angle.mean()
        return 1 / (1 + (-beta * (angle - threshold_angle)).exp())

    return smooth_exp_confidence(angle, beta=12.5, threshold_angle=15 / 180 * torch.pi)  # smooth choice


def adaptive_biased_normal_loss_old(quat, normal_w, biased_normal_w, normal_gt, normal_x_uncer, normal_y_uncer,
                                    normal_z_uncer, pose, angle=None, mask=None):
    # quat:(B,R,4), normal_w:(B,R,3), biased_normal_w:(B,R,3), normal_gt:(B,R,3), pose:(B,4,4), mask:(B,R,1)
    R_c2w = pose[:, :3, :3]
    normal_gt_w = torch.bmm(R_c2w, normal_gt.permute(0, 2, 1)).permute(0, 2, 1)  # mono normal to world space
    normal_gt_w = torch.nn.functional.normalize(normal_gt_w, p=2, dim=-1)
    normal_w = torch.nn.functional.normalize(normal_w, p=2, dim=-1)
    biased_normal_w = torch.nn.functional.normalize(biased_normal_w, p=2, dim=-1)
    half_theta = torch.acos(quat[..., :1])  # (...,1)
    n = quat[..., 1:] / (1e-7 + torch.sin(half_theta))  # (...,3)
    w_biased = ...  # (B,R,1),
    w_origin = ...  # (B,R,1),

    if angle is None:
        with torch.no_grad():
            # detach gradient
            angle = torch.acos((normal_w * biased_normal_w).sum(dim=-1, keepdim=True).clip(-1,
                                                                                           1))  # (B,R,1), [0,180°],angle>5度基本可确定为高置信度wrong prior need biased normal
    w_biased = angle2confidence(angle)  # (B,R,1)
    w_origin = (1 - w_biased)  # (B,R,1)

    ########################################################################################################################

    l1 = torch.abs(normal_w - normal_gt_w).sum(dim=-1, keepdim=True)  # (B,R,1)
    cos = (1. - torch.sum(normal_w * normal_gt_w, dim=-1, keepdim=True))  # (B,R,1)
    l1_biased = torch.abs(biased_normal_w - normal_gt_w).sum(dim=-1, keepdim=True)  # (B,R,1)
    cos_biased = (1. - torch.sum(biased_normal_w * normal_gt_w, dim=-1, keepdim=True))  # (B,R,1)

    l1 = l1.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    cos = cos.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    l1_biased = l1_biased.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    cos_biased = cos_biased.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:
        M = mask.float().sum()
        if M == 0:
            return torch.tensor(0.0, device=mask.device), torch.tensor(0.0, device=mask.device), torch.tensor(0.0,
                                                                                                              device=mask.device), torch.tensor(
                0.0, device=mask.device)
        l1_mean = (l1 * mask.float() * w_origin).sum() / M
        cos_mean = (cos * mask.float() * w_origin).sum() / M
        l1_biased_mean = (l1_biased * mask.float() * w_biased).sum() / M
        cos_biased_mean = (cos_biased * mask.float() * w_biased).sum() / M
        return l1_mean, cos_mean, l1_biased_mean, cos_biased_mean
    return (l1 * w_origin).mean(), (cos * w_origin).mean(), (l1_biased * w_biased).mean(), (
                cos_biased * w_biased).mean()
    pass


def adaptive_biased_normal_loss(quat, normal_w, biased_normal_w, normal_gt, normal_x_uncer, normal_y_uncer,
                                normal_z_uncer, pose, angle=None, mask=None):
    # quat:(B,R,4), normal_w:(B,R,3), biased_normal_w:(B,R,3), normal_gt:(B,R,3), pose:(B,4,4), mask:(B,R,1)
    R_c2w = pose[:, :3, :3]
    normal_gt_w = torch.bmm(R_c2w, normal_gt.permute(0, 2, 1)).permute(0, 2, 1)  # mono normal to world space
    normal_gt_w = torch.nn.functional.normalize(normal_gt_w, p=2, dim=-1)
    normal_w = torch.nn.functional.normalize(normal_w, p=2, dim=-1)
    biased_normal_w = torch.nn.functional.normalize(biased_normal_w, p=2, dim=-1)
    half_theta = torch.acos(quat[..., :1])  # (...,1)
    n = quat[..., 1:] / (1e-7 + torch.sin(half_theta))  # (...,3)

    if angle is None:
        with torch.no_grad():
            # detach gradient
            angle = torch.acos((normal_w * biased_normal_w).sum(dim=-1, keepdim=True).clip(-1,
                                                                                           1))  # (B,R,1), [0,180°],angle>5度基本可确定为高置信度wrong prior need biased normal
    w_biased = angle2confidence(angle)  # (B,R,1)
    w_origin = (1 - w_biased)  # (B,R,1)

    l1 = torch.abs(normal_w - normal_gt_w).sum(dim=-1, keepdim=True)  # (B,R,1)
    cos = (1. - torch.sum(normal_w * normal_gt_w, dim=-1, keepdim=True))  # (B,R,1)
    l1_biased = torch.abs(biased_normal_w - normal_gt_w).sum(dim=-1, keepdim=True)  # (B,R,1)
    cos_biased = (1. - torch.sum(biased_normal_w * normal_gt_w, dim=-1, keepdim=True))  # (B,R,1)

    l1_x = torch.abs(normal_w[:, :, 0] - normal_gt_w[:, :, 0]).unsqueeze(-1)
    l1_y = torch.abs(normal_w[:, :, 1] - normal_gt_w[:, :, 1]).unsqueeze(-1)
    l1_z = torch.abs(normal_w[:, :, 2] - normal_gt_w[:, :, 2]).unsqueeze(-1)
    KL_loss_x = KL_divergence(l1_x, normal_x_uncer).mean()
    KL_loss_y = KL_divergence(l1_y, normal_y_uncer).mean()
    KL_loss_z = KL_divergence(l1_z, normal_z_uncer).mean()
    KL_loss = KL_loss_x + KL_loss_y + KL_loss_z

    l1_x_biased = torch.abs(biased_normal_w[:, :, 0] - normal_gt_w[:, :, 0]).unsqueeze(-1)
    l1_y_biased = torch.abs(biased_normal_w[:, :, 1] - normal_gt_w[:, :, 1]).unsqueeze(-1)
    l1_z_biased = torch.abs(biased_normal_w[:, :, 2] - normal_gt_w[:, :, 2]).unsqueeze(-1)
    KL_loss_x_biased = KL_divergence(l1_x_biased, normal_x_uncer).mean()
    KL_loss_y_biased = KL_divergence(l1_y_biased, normal_y_uncer).mean()
    KL_loss_z_biased = KL_divergence(l1_z_biased, normal_z_uncer).mean()
    KL_loss_biased = KL_loss_x_biased + KL_loss_y_biased + KL_loss_z_biased

    l1 = l1.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    cos = cos.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    l1_biased = l1_biased.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    cos_biased = cos_biased.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:  # True
        M = mask.float().sum()
        if M == 0:
            return (
                torch.tensor(0.0, device=mask.device),
                torch.tensor(0.0, device=mask.device),
                torch.tensor(0.0,device=mask.device),
                torch.tensor(0.0, device=mask.device),
                torch.tensor(0.0, device=mask.device),
                torch.tensor(0.0, device=mask.device)
                    )
        l1_mean = (l1 * mask.float() * w_origin).sum() / M
        cos_mean = (cos * mask.float() * w_origin).sum() / M
        l1_biased_mean = (l1_biased * mask.float() * w_biased).sum() / M
        cos_biased_mean = (cos_biased * mask.float() * w_biased).sum() / M
        if torch.isnan(l1_mean):            l1_mean = torch.zeros_like(l1_mean)
        if torch.isnan(cos_mean):           cos_mean = torch.zeros_like(cos_mean)
        if torch.isnan(l1_biased_mean):     l1_biased_mean = torch.zeros_like(l1_biased_mean)
        if torch.isnan(cos_biased_mean):    cos_biased_mean = torch.zeros_like(cos_biased_mean)
        if torch.isnan(KL_loss):            KL_loss = torch.zeros_like(KL_loss)
        if torch.isnan(KL_loss_biased):     KL_loss_biased = torch.zeros_like(KL_loss_biased)
        return l1_mean, cos_mean, l1_biased_mean, cos_biased_mean, KL_loss, KL_loss_biased
    print('NO KL!')
    return (l1 * w_origin).mean(), (cos * w_origin).mean(), (l1_biased * w_biased).mean(), (cos_biased * w_biased).mean(), 0 , 0


def KL_divergence(P, Q):
    P = P / (P.sum(dim=1, keepdim=True) + 1e-7)
    Q = Q / (Q.sum(dim=1, keepdim=True) + 1e-7)
    if (P < 0).any():
        print("P 中存在小于 0 的元素")
    if (Q < 0).any():
        print("P 中存在小于 0 的元素")
    return (P * (torch.log(P + 1e-7) - torch.log(Q + 1e-7)))


class ImplicitReconLoss(nn.Module):
    def __init__(self,
                 lambda_rgb_l1=1.0,
                 lambda_rgb_mse=0.0,
                 lambda_edge_l1=1.0,
                 lambda_edge_mse=0.0,
                 lambda_s3im=0.0,
                 lambda_eik=0.05,
                 lambda_smooth=0.005,
                 lambda_normal=0.0,
                 lambda_depth=0.0,
                 lambda_curvature=0.0,
                 lambda_pts_sdf_l1=0.0,
                 lambda_pts_normal=0.0,
                 lambda_nb_regu=0.0,
                 lambda_ab_normal=0.0,
                 lambda_ab_depth=0.0,
                 lambda_ab_smooth=0.0,
                 lambda_ab_kl_normal=1.0,
                 lambda_ab_kl_depth=1.0,
                 lambda_mv=0.0,       # 论文 λm：multi-view consistency loss weight
                 w_edge=0.0,
                 optim_conf=None):
        super().__init__()

        def sequential_lr(progress, lr):
            # 1. lr: float
            # 2. lr: list[4]: (start_progress, end_progress, start_lr, end_lr)
            if isinstance(lr, (int, float)):
                return lr
            return lr[2] + min(1.0, max(0.0, (progress - lr[0]) / (lr[1] - lr[0]))) * (lr[3] - lr[2])

        from functools import partial
        self.lambda_rgb_l1 = partial(sequential_lr, lr=lambda_rgb_l1)
        self.lambda_rgb_mse = partial(sequential_lr, lr=lambda_rgb_mse)

        self.lambda_edge_l1 = partial(sequential_lr, lr=lambda_edge_l1)
        self.lambda_edge_mse = partial(sequential_lr, lr=lambda_edge_mse)

        self.lambda_s3im = partial(sequential_lr, lr=lambda_s3im)
        self.lambda_eik = partial(sequential_lr, lr=lambda_eik)
        self.lambda_smooth = partial(sequential_lr, lr=lambda_smooth)
        self.lambda_normal = partial(sequential_lr, lr=lambda_normal)
        self.lambda_depth = partial(sequential_lr, lr=lambda_depth)
        # self.lambda_curvature = partial(sequential_lr, lr=lambda_curvature)
        self.lambda_curvature = lambda_curvature  # [CHANGE-4]
        self.lambda_pts_sdf_l1 = partial(sequential_lr, lr=lambda_pts_sdf_l1)
        self.lambda_pts_normal = partial(sequential_lr, lr=lambda_pts_normal)
        self.lambda_nb_regu = partial(sequential_lr, lr=lambda_nb_regu)
        self.lambda_ab_normal = partial(sequential_lr, lr=lambda_ab_normal)
        self.lambda_ab_depth = partial(sequential_lr, lr=lambda_ab_depth)
        self.lambda_ab_smooth = partial(sequential_lr, lr=lambda_ab_smooth)
        self.lambda_ab_kl_normal = partial(sequential_lr, lr=lambda_ab_kl_normal)
        self.lambda_ab_kl_depth = partial(sequential_lr, lr=lambda_ab_kl_depth)

        self.init_lambda_curvature = lambda_curvature

        self.w_edge = w_edge
        self.lambda_mv = lambda_mv   # 论文 λm：multi-view consistency loss weight，普通数字不走 scheduler

        self.warm_up_end = getattr(optim_conf.sched, 'warm_up_end', 2000)
        self.anneal_quat_end = getattr(optim_conf.sched, 'anneal_quat_end', 0.2)
        self.if_reweight = getattr(optim_conf.sched, 'if_reweight', False)
        self.re_weight_params = getattr(optim_conf.sched, 're_weight_params', [25, 15, 2])
        self.patch_size = (32, 32)  # patch size is applied in depth_loss or s3im_loss
        self.torch_l1 = torch.nn.L1Loss()
        self.s3im = S3IM()

    def set_curvature_weight(self, cur_step, anneal_levels, grow_rate):
        # 1.38098是grid res指数增长系数
        sched_weight = self.init_lambda_curvature
        if cur_step <= self.warm_up_end:
            sched_weight *= cur_step / self.warm_up_end
        else:
            decay_factor = grow_rate ** (anneal_levels - 1)
            sched_weight /= decay_factor
        self.lambda_curvature = sched_weight

    def set_patch_size(self, num_rays=1024):
        a = [i for i in range(1, int(num_rays ** 0.5) + 1) if num_rays % i == 0][-1]
        self.patch_size = (a, num_rays // a)

    def forward(self, output, sample, prog):
        # prog: [0,1] 代表百分比训练进度用来控制sequential_lr
        outside = output['outside']  # (B, R, 1) out of scene_aabb
        mask = sample['mask']  # prior mask

        if output.get('rays_fg', None) is not None:  # occ enabled
            foreground_mask = output['rays_fg']  # (B, R, 1)
        else:
            sdf = output['sdf']
            foreground_mask = (sdf > 0.).any(dim=-2) & (sdf < 0.).any(dim=-2)  # foreground mask is scene mask

        # TODO：biased angle guided rgb loss
        if_angle_guided_weighting = output.get('angle', None) is not None and self.if_reweight
        angle_guided_weight = None
        anneal_start_guided_weighting = self.anneal_quat_end
        anneal_end_regu = 0.0
        if if_angle_guided_weighting and prog > anneal_start_guided_weighting:
            angle_guided_weight = angle2weight(output['angle'], self.re_weight_params)  # (B,R,1)
            angle_guided_weight[~foreground_mask] = 1.0  # only for foreground sdf scene

        # Accumulate loss
        losses = {}
        # 1. eikonal_loss
        loss_eik = eikonal_loss(output['gradient_eik'], mask=None)
        losses['eik'] = loss_eik
        loss = self.lambda_eik(prog) * loss_eik
        # 2. l1 rgb
        if self.lambda_rgb_l1(prog) > 0:
            loss_rgb_l1 = l1_loss(output['rgb'], sample['rgb'], mask=(~outside), weight=angle_guided_weight)
            loss += self.lambda_rgb_l1(prog) * loss_rgb_l1
            losses['rgb_l1'] = loss_rgb_l1
        # 3. mse rgb
        if self.lambda_rgb_mse(prog) > 0:
            loss_rgb_mse = mse_loss(output['rgb'], sample['rgb'], mask=(~outside))
            loss += self.lambda_rgb_mse(prog) * loss_rgb_mse
            losses['rgb_mse'] = loss_rgb_mse
        if self.lambda_edge_l1(prog) > 0:
            loss_edge_l1 = l1_loss(output['edge'], sample['edge'], mask=(~outside),
                                            weight=angle_guided_weight)
            loss += self.w_edge * self.lambda_edge_l1(prog) * loss_edge_l1
            losses['edge_l1'] = loss_edge_l1
        # 3. mse edge
        if self.lambda_edge_mse(prog) > 0:
            loss_edge_mse = l1_loss(output['edge'], sample['edge'], mask=(~outside))
            loss += self.w_edge * self.lambda_edge_mse(prog) * loss_edge_mse
            losses['edge_mse'] = loss_edge_mse
        # 4. smooth_loss
        if self.lambda_smooth(prog) > 0:
            loss_smooth = smooth_loss(output['gradient_smooth'], output['gradient_smooth_neighbor'],
                                      mask=(~outside) & foreground_mask)
            loss += self.lambda_smooth(prog) * loss_smooth
            losses['smooth'] = loss_smooth
        # 5. normal_loss
        if self.lambda_normal(prog) > 0:
            loss_normal_l1, loss_normal_cos = normal_loss(output['normal'], sample['normal'],
                                                          mask=(~outside) & foreground_mask & mask)  # bg或者object的平整区域
            loss += self.lambda_normal(prog) * (loss_normal_l1 + loss_normal_cos)
            losses['normal_l1'] = loss_normal_l1
            losses['normal_cos'] = loss_normal_cos
        # 6. depth_loss
        if self.lambda_depth(prog) > 0:
            loss_depth = depth_loss(output['depth'], 50 * sample['depth'] + 0.5,
                                    mask=(~outside) & foreground_mask & mask, monocular=True,
                                    patch_size=self.patch_size)
            loss += self.lambda_depth(prog) * loss_depth
            losses['depth'] = loss_depth
        # 7. curvature_loss
        if self.lambda_curvature > 0:
            loss_curvature = curvature_loss(output['hessian'], mask=None)
            loss += self.lambda_curvature * loss_curvature
            losses['curvature'] = loss_curvature
        # 8. pts_sdf_l1
        if self.lambda_pts_sdf_l1(prog) > 0 and 'pts' in sample:
            loss_pts_sdf_l1 = l1_loss(output['pts_sdf'], torch.zeros_like(output['pts_sdf']),
                                      mask=sample['pts_confidence'])
            loss += self.lambda_pts_sdf_l1(prog) * loss_pts_sdf_l1
            losses['pts_sdf_l1'] = loss_pts_sdf_l1
        # 9. pts_normal
        if self.lambda_pts_normal(prog) > 0 and 'pts' in sample:
            loss_pts_normal_l1, loss_pts_normal_cos = normal_loss(output['pts_gradient'], sample['pts_normal'],
                                                                  mask=sample['pts_confidence'])
            loss += self.lambda_pts_normal(prog) * (loss_pts_normal_l1 + loss_pts_normal_cos)
            losses['pts_normal_l1'] = loss_pts_normal_l1
            losses['pts_normal_cos'] = loss_pts_normal_cos
        # 10. s3im
        '''
        if self.lambda_s3im(prog) > 0:
            loss_s3im = self.s3im(output['rgb'], sample['rgb'], self.patch_size)
            if not torch.isnan(self.lambda_s3im(prog) * loss_s3im):
                loss += self.lambda_s3im(prog) * loss_s3im
                losses['s3im'] = loss_s3im
            else:
                loss += torch.zeros_like(loss_s3im)
                losses['s3im'] = loss_s3im
        '''
        # 11. nb_regu: ignore
        if self.lambda_nb_regu(prog) > 0 and output.get('quat', None) is not None and prog < anneal_end_regu:
            loss_nb_regu = nb_regu_loss(output['quat'], output['normal_w'], mask=(~outside) & foreground_mask)
            loss += self.lambda_nb_regu(prog) * loss_nb_regu
            losses['nb_regu'] = loss_nb_regu

        # 12. adaptive_biased_normal
        if self.lambda_ab_normal(prog) > 0:
            loss_ab_normal_l1, loss_ab_normal_cos, loss_ab_biased_l1, loss_ab_biased_cos, loss_ab_normal_KL, loss_ab_biased_normal_KL = \
                adaptive_biased_normal_loss(
                    output['quat'],
                    output['normal_w'],
                    output['biased_normal_w'],
                    sample['normal'],
                    sample['normal_x_uncer'],
                    sample['normal_y_uncer'],
                    sample['depth_uncer'],
                    sample['pose'],
                    mask=(~outside) & foreground_mask & mask
                )
            ab_normal_loss = loss_ab_normal_l1 + loss_ab_normal_cos + loss_ab_biased_l1 + loss_ab_biased_cos
            kl_normal_loss = loss_ab_normal_KL + loss_ab_biased_normal_KL
            if (not torch.isnan(self.lambda_ab_normal(prog) * ab_normal_loss + self.lambda_ab_kl_normal(prog) * kl_normal_loss)):
                loss += self.lambda_ab_normal(prog) * ab_normal_loss + self.lambda_ab_kl_normal(prog) * kl_normal_loss
                losses['ab_normal_l1'] = loss_ab_normal_l1
                losses['ab_normal_cos'] = loss_ab_normal_cos
                losses['ab_biased_l1'] = loss_ab_biased_l1
                losses['ab_biased_cos'] = loss_ab_biased_cos
                losses['loss_ab_normal_KL'] = loss_ab_normal_KL
                losses['loss_ab_biased_normal_KL'] = loss_ab_biased_normal_KL
            else:
                loss+= torch.zeros_like(loss_ab_normal_l1)
                losses['ab_normal_l1']              = (loss_ab_normal_l1)
                losses['ab_normal_cos']             = (loss_ab_normal_cos)
                losses['ab_biased_l1']              = (loss_ab_biased_l1)
                losses['ab_biased_cos']             = (loss_ab_biased_cos)
                losses['loss_ab_normal_KL']         = (loss_ab_normal_KL)
                losses['loss_ab_biased_normal_KL']  = (loss_ab_biased_normal_KL)
        # 13. ab_depth
        if self.lambda_ab_depth(prog) > 0:
            lambda_ab_depth, KL_depth_loss = \
                adaptive_depth_loss(
                    output['angle'],
                    output['depth'],
                    50 * sample['depth'] + 0.5,
                    sample['depth_uncer'],
                    mask=(~outside) & foreground_mask & mask,
                    monocular=True,
                    patch_size=self.patch_size
                )

            if not torch.isnan(self.lambda_ab_depth(prog) * lambda_ab_depth + self.lambda_ab_kl_depth(prog) * KL_depth_loss):
                loss += self.lambda_ab_depth(prog) * lambda_ab_depth + self.lambda_ab_kl_depth(prog) * KL_depth_loss
                losses['ab_depth'] = lambda_ab_depth
            else:
                loss += torch.zeros_like(lambda_ab_depth)
                losses['ab_depth'] = lambda_ab_depth
        # 14. ab_smooth
        if self.lambda_ab_smooth(prog) > 0:
            loss_ab_smooth = adaptive_smooth_loss(
                output['angle'],
                output['gradient_smooth'],
                output['gradient_smooth_neighbor'],
                mask=(~outside) & foreground_mask
            )
            loss += self.lambda_ab_smooth(prog) * loss_ab_smooth
            losses['ab_smooth'] = loss_ab_smooth
        # 15. multi-view-consistent depth loss
        if 'visibility' in output:
            raydf_loss = torch.abs(output['depth_mv'] - output['depth_mv_gt'])[:,:,0] * output['visibility']  # (B, half)
            raydf_loss = raydf_loss / (1e-6 + output['visibility'])
            raydf_loss = raydf_loss.mean()
            losses['mv_visibility'] = output['visibility'].mean()
            if not torch.isnan(raydf_loss):
                loss += self.lambda_mv * raydf_loss
        losses['total'] = loss

        for item in losses:
            if torch.isnan(losses[item]):
                print(item)
        if torch.isnan(loss):
            print('loss is nan')
        return losses
