"""Draw the implemented future-DP copy; reads source/config only, no devices.

Exports editable SVG, high-resolution PNG, vector PDF and a provenance manifest.
All layout is repository-native vector drawing, independent of model runtimes.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault('MPLCONFIGDIR', '/tmp/future_dp_mlp_diagram_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
COLORS = {
    'ink': '#19304B', 'muted': '#65778C', 'line': '#8C9EB1',
    'blue': '#266AD6', 'blue_bg': '#EFF5FF',
    'green': '#13866C', 'green_bg': '#EDF9F3',
    'amber': '#A8761B', 'amber_bg': '#FFF8E9',
    'teal': '#087F95', 'teal_bg': '#EBF8FC',
    'purple': '#7147BA', 'purple_bg': '#F4F0FD',
    'pink': '#B8417C', 'pink_bg': '#FFF1F7',
    'neutral': '#F5F8FC', 'border': '#DCE5EE', 'white': '#FFFFFF',
}


def font_path(bold=False):
    query = 'Noto Sans CJK SC' + (':style=Bold' if bold else '')
    path = subprocess.check_output(['fc-match', '-f', '%{file}', query], text=True).strip()
    fontManager.addfont(path)
    return path


def main():
    config_path = ROOT/'placement_future_dp_mlp/config.json'
    c = json.loads(config_path.read_text())
    assert (c['d_model'], c['state_dim'], c['horizon']) == (128, 7, 16)
    assert (c['n_layers'], c['n_heads']) == (4, 4)
    assert (c['vision_hz'], c['tactile_hz'], c['control_hz'], c['num_inference_steps']) == (5, 50, 15, 10)
    assert (c['vision_grid'], c['vision_feature_stride'], c['tactile_grid'], c['tactile_downsample']) == (8, 16, 8, 2)
    assert all(c[name] for name in ('tactile_queries_vision', 'tactile_only_gating',
                                    'tactile_difference_token', 'normalize_modality_features'))
    updated = '2026-11-20'
    regular, bold = font_path(), font_path(True)
    plt.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'axes.unicode_minus': False})
    fig, ax = plt.subplots(figsize=(22.4, 18.2), facecolor='white')
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 2240), ylim=(1820, 0)); ax.axis('off')
    nodes, edges, labels = [], [], []

    def text(x, y, value, size=14, color='ink', weight=False, ha='left', owner=None):
        item = ax.text(x, y, value, ha=ha, va='center', linespacing=1.55,
                       fontproperties=FontProperties(fname=bold if weight else regular, size=size),
                       color=COLORS.get(color, color), zorder=10)
        labels.append((item, owner))
        return item

    def rect(key, x, y, w, h, color='border', fill='white', radius=14, dashed=False, shadow=False):
        if shadow:
            ax.add_patch(FancyBboxPatch((x, y+5), w, h,
                boxstyle=f'round,pad=0,rounding_size={radius}', facecolor='#DCE5EF',
                edgecolor='none', alpha=.35, zorder=0))
        patch = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}',
            facecolor=COLORS.get(fill, fill), edgecolor=COLORS.get(color, color),
            linewidth=1.4, linestyle=(0, (5, 4)) if dashed else '-', zorder=1)
        patch.set_gid('node_'+key); ax.add_patch(patch)
        nodes.append(dict(id=key, rect=[x, y, w, h]))
        return (x, y, w, h)

    def card(key, x, y, w, h, title, body, color, fill, ts=17, bs=13.8):
        box = rect(key, x, y, w, h, color, fill)
        text(x+w/2, y+29, title, ts, color, True, 'center', box)
        text(x+w/2, y+42+(h-42)/2, body, bs, ha='center', owner=box)
        return box

    def path(key, source, target, points, color='line', dashed=False, width=1.8):
        for a, b in zip(points[:-2], points[1:-1]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=COLORS[color], lw=width,
                    linestyle=(0, (5, 4)) if dashed else '-', zorder=3)
        arrow = FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>',
            mutation_scale=15, color=COLORS[color], lw=width,
            linestyle=(0, (5, 4)) if dashed else '-', shrinkA=0, shrinkB=1, zorder=4)
        arrow.set_gid('edge_'+key); ax.add_patch(arrow)
        edges.append(dict(id=key, source=source, target=target, points=points, dashed=dashed))

    # Header and a restrained modality legend.
    text(50, 50, '多模态未来轨迹 DP', 29, weight=True)
    text(50, 101, '触觉引导视觉注意力 · 接触感知门控 · 姿态纠正 · 独立释放结果预测', 18, 'muted')
    badge = rect('version', 1590, 28, 600, 58, 'border', 'neutral', 29)
    text(1890, 57, 'placement_future_dp_mlp  |  默认训练配置', 13.8, 'muted', ha='center', owner=badge)
    for x, label, col in [(50, '视觉', 'blue'), (240, '触觉', 'green'), (430, '本体状态', 'amber'),
                           (680, '姿态条件', 'teal'), (930, '动作规划', 'purple'), (1180, '释放预测', 'pink')]:
        ax.plot([x, x+32], [149, 149], color=COLORS[col], lw=4, solid_capstyle='round')
        text(x+45, 149, label, 13.8, col)
    text(2190, 149, '实线：特征流   虚线：去噪迭代', 12.8, 'muted', ha='right')

    # Shared encoders. Frequencies refer to model use, not hardware configuration.
    card('vision', 50, 195, 650, 265, '视觉输入 / 共享视觉编码器 · 5 Hz',
         'RGB 128×128 → ResNet-18（总步幅 16）\n8×8 空间特征 → Linear 512→128\n'
         '空间位置编码 + 帧时间编码\nV_t：[B, N_v×64, 128]，默认 4 帧共 256 个 Token\n复用图像内容特征，每次决策更新帧龄编码',
         'blue', 'blue_bg', bs=14.6)
    card('tactile', 740, 195, 790, 265, '双指剪切历史 / 共享 CNN + 因果 GRU',
         '每指 shear_x / shear_y：240×320 → 2×2 平均 → 120×160\n'
         '四层步幅 2 的 CNN：2→16→32→64→64，得到 8×10\n'
         '池化 8×8 → 每指 128 维 → 双指拼接 256 维\n'
         '单向 GRU（默认 32 对）→ 投影 128，取最新 h_t\n'
         'Δf_t：约 200 ms 的逐帧 CNN 首尾差分 → 投影 128',
         'green', 'green_bg', bs=13.6)
    card('state', 1570, 195, 620, 265, '本体状态 / 因果采样 · 15 Hz',
         '实测 TCP 位姿6维 + 夹爪状态1维\n按训练统计量标准化\n'
         '取截至决策时刻的最新实测状态 s_t\n当前 s_t：[B,7]',
         'amber', 'amber_bg', bs=14.6)
    context = rect('snapshot', 50, 505, 2140, 90, 'border', 'neutral')
    text(1120, 533, '共享因果观测快照  ·  视觉 V_t  ·  触觉 h_t、Δf_t  ·  本体 s_t', 18, weight=True, ha='center', owner=context)
    text(1120, 568, '观测时间 ≤ 决策时间 t  ·  未来示范动作仅作为训练目标',
         13.3, 'muted', ha='center', owner=context)
    for key, x, col in [('vision', 375, 'blue'), ('tactile', 1135, 'green'), ('state', 1880, 'amber')]:
        path(key+'_snapshot', key, 'snapshot', [(x, 460), (x, 505)], col)

    # Auxiliary heads run once per observation; actor contact gates remain private.
    card('contact', 50, 650, 570, 170, 'Contact Head · 当前接触',
         'h_t → MLP 128→128→1 → logit ℓ_t\nℓ_t 进入门控\nSigmoid(ℓ_t) 得到接触概率',
         'green', 'green_bg', bs=13.8)
    card('orientation', 660, 650, 870, 170, 'Orientation Correction Head · 当前剩余姿态修正',
         '专用视觉加权池化128 + h_t 128 + s_t 7 → MLP 263→128→3\n'
         '预测 Δr_t：[B,3]，TCP 局部旋转向量，单位 rad\n作为动作与释放分支的预测条件',
         'teal', 'teal_bg', bs=14.1)
    path('snapshot_contact', 'snapshot', 'contact', [(335, 595), (335, 650)], 'green')
    path('snapshot_orientation', 'snapshot', 'orientation', [(1095, 595), (1095, 650)], 'teal')

    # Independent release lane. No path from contact gate or actor Transformer.
    release = rect('release_branch', 1570, 650, 620, 930, 'pink', 'pink_bg', shadow=True)
    text(1880, 685, '独立 Release Outcome 分支', 20, 'pink', True, 'center', release)
    text(1880, 722, '共享编码器，使用独立融合 MLP', 12.7, 'pink', ha='center', owner=release)
    card('release_inputs', 1620, 765, 520, 170, '当前观测摘要 + 预测姿态条件',
         '专用视觉加权池化：128维\n最新因果触觉 h_t：128维\n最新状态 s_t：7维；预测 Δr_t：3维',
         'pink', 'white', ts=15.8, bs=13.8)
    card('release_concat', 1620, 995, 520, 100, '特征拼接',
         '128 + 128 + 7 + 3 = 266维', 'pink', 'white', ts=16, bs=14.8)
    card('release_mlp', 1620, 1150, 520, 105, '轻量融合 MLP',
         'Linear 266→128 → SiLU → Linear 128→1', 'pink', 'white', ts=16, bs=13.4)
    card('release_probability', 1620, 1320, 520, 120, 'Sigmoid → p_release-success',
         'ready_probability：[B]', 'pink', 'white', ts=18, bs=15)
    text(1880, 1500, '从当前状态执行规定的渐进释放流程后\n最终稳定放置成功的概率',
         14.8, 'pink', True, 'center', release)
    for key, source, start, end, target in [
            ('release_inputs_concat', 'release_inputs', (1880, 935), (1880, 995), 'release_concat'),
            ('release_concat_mlp', 'release_concat', (1880, 1095), (1880, 1150), 'release_mlp'),
            ('release_mlp_probability', 'release_mlp', (1880, 1255), (1880, 1320), 'release_probability')]:
        path(key, source, target, [start, end], 'pink')
    path('snapshot_release', 'snapshot', 'release_branch', [(1880, 595), (1880, 650)], 'pink')
    path('orientation_release', 'orientation', 'release_inputs',
         [(1530, 735), (1550, 735), (1550, 850), (1620, 850)], 'teal')

    # Actor lane: full future candidate set, not a growing observation prefix.
    actor = rect('actor_branch', 50, 910, 1480, 670, 'purple', 'purple_bg', shadow=True)
    text(90, 944, '完整未来轨迹 Diffusion Policy', 21, 'purple', True, owner=actor)
    card('action_query', 90, 980, 1400, 95, '每轮构造动作 Token [B,16,128]',
         'E_action(A_k) + E_diffusion(k) + E_state(s_t) + MLP_ori(预测 Δr_t) + E_future(j)',
         'purple', 'white', ts=16.8, bs=15)
    text(1090, 1090, '姿态投影末层零初始化，训练与采样均使用预测值', 11.1, 'teal', ha='center')
    path('orientation_action', 'orientation', 'action_query',
         [(1095, 820), (1095, 865), (1310, 865), (1310, 980)], 'teal')
    text(1195, 846, '预测姿态条件', 12.2, 'teal', ha='center')
    path('contact_actor', 'contact', 'actor_branch', [(335, 820), (335, 910)], 'green')
    text(315, 868, '门控条件', 12.1, 'green', ha='right')
    path('snapshot_actor', 'snapshot', 'actor_branch',
         [(50, 550), (24, 550), (24, 1010), (50, 1010)], 'line')

    block = rect('decoder', 90, 1110, 1400, 250, 'purple', 'white', 12)
    text(115, 1136, 'Transformer Decoder Layer × 4', 15.3, 'purple', True, owner=block)
    text(1465, 1136, '隐藏维128 · 4 heads · 残差连接 / LayerNorm', 11.5, 'muted', ha='right', owner=block)
    card('self_attention', 115, 1167, 290, 99, '动作 Self-Attention',
         '16个未来动作 token\n联合去噪，相互可见', 'purple', 'purple_bg', ts=15.3, bs=12.9)
    card('visual_attention', 460, 1165, 335, 75, '视觉 Cross-Attention',
         'Q=动作，K/V=V_t', 'blue', 'blue_bg', ts=15.2, bs=12.8)
    card('tactile_attention', 460, 1265, 335, 78, '触觉引导视觉 Cross-Attention',
         'Q=h_t，K/V=V_t，响应加 Δf_t', 'green', 'green_bg', ts=13.0, bs=11.8)
    card('decoder_observation', 115, 1280, 290, 63, '当前观测条件',
         'V_t、h_t、Δf_t、ℓ_t', 'teal', 'teal_bg', ts=13.0, bs=10.8)
    card('gating', 865, 1265, 290, 78, 'Contact-aware Gating',
         '[h_t, Δf_t, ℓ_t] → W_V、W_T', 'green', 'green_bg', ts=14.0, bs=11.8)
    card('ffn', 1215, 1178, 250, 132, '融合 + FFN',
         '双路独立 LayerNorm\n按通道加权后拼接投影\nLinear 256→128 + 残差', 'purple', 'purple_bg', ts=15.3, bs=11.7)
    path('query_self', 'action_query', 'self_attention',
         [(260, 1075), (260, 1098), (104, 1098), (104, 1158), (260, 1158), (260, 1167)], 'purple')
    path('self_visual', 'self_attention', 'visual_attention', [(405, 1203), (460, 1203)], 'purple')
    path('observed_vision', 'decoder_observation', 'visual_attention',
         [(405, 1294), (425, 1294), (425, 1224), (460, 1224)], 'blue')
    path('observed_tactile', 'decoder_observation', 'tactile_attention', [(405, 1304), (460, 1304)], 'green')
    path('observed_gate', 'decoder_observation', 'gating',
         [(405, 1330), (429, 1330), (429, 1350), (1008, 1350), (1008, 1343)], 'teal')
    path('visual_fusion', 'visual_attention', 'ffn', [(795, 1203), (1215, 1203)], 'blue')
    path('tactile_fusion', 'tactile_attention', 'ffn',
         [(795, 1304), (830, 1304), (830, 1247), (1215, 1247)], 'green')
    path('gate_ffn', 'gating', 'ffn', [(1155, 1304), (1185, 1304), (1185, 1285), (1215, 1285)], 'purple')
    text(1010, 1230, '触觉引导响应每次规划计算一次', 10.3, 'green', ha='center')

    card('epsilon_head', 90, 1410, 420, 85, 'LayerNorm + 动作 MLP',
         '噪声预测 ε：[B,16,6]', 'purple', 'white', ts=16, bs=13.5)
    card('ddim', 570, 1410, 350, 85, 'DDIM 更新 × 10',
         '固定当前观测，迭代更新动作序列', 'purple', 'white', ts=16, bs=12.7)
    card('future_plan', 980, 1410, 510, 85, '完整未来 TCP 目标：[B,16,6]',
         '平移3维 + 旋转向量3维', 'purple', 'white', ts=16.1, bs=13.5)
    path('decoder_head', 'ffn', 'epsilon_head',
         [(1340, 1310), (1340, 1384), (300, 1384), (300, 1410)], 'purple')
    path('head_ddim', 'epsilon_head', 'ddim', [(510, 1452.5), (570, 1452.5)], 'purple')
    path('ddim_plan', 'ddim', 'future_plan', [(920, 1452.5), (980, 1452.5)], 'purple')
    path('ddim_loop', 'ddim', 'action_query',
         [(745, 1410), (745, 1398), (1510, 1398), (1510, 1027), (1490, 1027)], 'purple', True, 1.4)
    text(790, 1535, '同一实测 TCP 锚点 · 目标时间 t + j/15（j=1…16）· 未来约1.067秒',
         14.5, 'purple', True, 'center', actor)

    # Interpretation, separate from executable robot control.
    for key, x, w, title, body, color, fill in [
        ('cache_note', 50, 690, '异步观测与完整规划',
         '视觉按 5 Hz 选帧，动作时间网格 15 Hz。\nLeRobot 独立保存标称 50 Hz 原生触觉。', 'blue', 'blue_bg'),
        ('independence_note', 780, 750, '去噪时复用观测分支结果',
         '触觉引导响应和逐通道门控每层计算一次。\nDDIM 各轮重算动作查询及其视觉响应。', 'teal', 'teal_bg'),
        ('scope_note', 1570, 620, '模型输出与机器人执行',
         '发送线程默认以 15 Hz 发送 TCP 目标。\n渐进释放控制器处理释放成功概率。', 'pink', 'pink_bg')]:
        card(key, x, 1620, w, 125, title, body, color, fill, ts=15.5, bs=12.6)
    text(50, 1786, '联合损失：L_diffusion + 0.2 L_contact + L_outcome + L_orientation + L_alignment（有效标签掩码）',
         12.2, 'muted')
    text(2190, 1786, f'按当前源码与 config.json 绘制 · {updated}', 11.6, 'muted', ha='right')

    # A reproducible text-bound check catches clipped labels before export.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    clipping = []
    for label, owner in labels:
        bounds = label.get_window_extent(renderer).transformed(ax.transData.inverted())
        x0, x1 = sorted((bounds.x0, bounds.x1)); y0, y1 = sorted((bounds.y0, bounds.y1))
        if owner:
            x, y, w, h = owner
            if x0 < x+5 or x1 > x+w-5 or y0 < y+3 or y1 > y+h-3:
                clipping.append(label.get_text())
        if x0 < 0 or x1 > 2240 or y0 < 0 or y1 > 1820:
            clipping.append('outside canvas: '+label.get_text())
    if clipping:
        raise ValueError('Labels exceed allocated bounds: '+repr(clipping))

    stem = OUT/'future_dp_mlp_architecture'
    for fmt in ('svg', 'png', 'pdf'):
        fig.savefig(stem.with_suffix('.'+fmt), dpi=170 if fmt == 'png' else 100,
                    facecolor='white', metadata={'Title': 'Future DP + Independent Release MLP'})
    sources = [f'placement_future_dp_mlp/{name}' for name in
               ('model.py', 'encoders.py', 'config.py', 'config.json', 'training.py', 'alignment.py', 'geometry.py', 'targets.py')]
    manifest = dict(model='placement_future_dp_mlp', date=updated,
        model_config=c, sources={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources},
        nodes=nodes, edges=edges, text_bounds_check='passed',
        outputs=['future_dp_mlp_architecture.'+fmt for fmt in ('svg', 'png', 'pdf')])
    stem.with_suffix('.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    plt.close(fig)
    print(json.dumps(dict(outputs=manifest['outputs'], nodes=len(nodes), edges=len(edges),
                         text_bounds_check='passed'), ensure_ascii=False))


if __name__ == '__main__':
    main()
