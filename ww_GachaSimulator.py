import ctypes
import json
import subprocess
import sys
import tempfile
import time
import unicodedata
import webbrowser
from ctypes import wintypes
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from numba import njit, prange

if TYPE_CHECKING:
    def uint64(x=0) -> int: ...
else:
    from numba import uint64

# 随机数基准种子：设为 None 时使用当前时间戳，设为整数时可复现结果
BASE_SEED: int | None = None
SIMULATION_COUNT = 1_000_000

# 鸣潮抽卡规则常量
HARD_PITY_5 = 79  # 社区拟合软保底曲线在第 79 抽达到 100%（官方公示至多 80 抽）
HARD_PITY_4 = 10
MAX_CHAIN = 6
MAX_SHOP_EXCHANGES = 2
CORAL_EXCHANGE_COST = 360

CORAL_4STAR = 3
CORAL_4STAR_MAXED = 8
CORAL_5STAR = 15
CORAL_5STAR_MAXED = 40
CORAL_5STAR_STANDARD_BONUS = 30

CHAR_POOL_NON_UP_4STAR_WEAPONS = 20
WEAPON_POOL_NON_UP_4STAR_WEAPONS = 17

DEFAULT_STANDARD_5STARS = {
    '凌阳': -1,
    '安可': -1,
    '卡卡罗': -1,
    '鉴心': -1,
    '维里奈': -1,
}
DEFAULT_4STARS = {
    '散华': 6,
    '白芷': 6,
    '釉瑚': 6,
    '炽霞': 6,
    '莫特斐': 6,
    '渊武': 6,
    '灯灯': 6,
    '秧秧': 6,
    '秋水': 6,
    '桃祈': 6,
    '丹瑾': 6,
    '卜灵': 6,
}
DEFAULT_RATE_UP_4STARS = ['炽霞', '丹瑾', '卜灵']

# 预计算五星单抽概率表 (下标 = 本轮第几抽，1-indexed)
# 1-65 抽: 0.8%；66-70 抽: +4%/抽；71-75 抽: +8%/抽；76-78 抽: +10%/抽；79 抽: 100%
RATE_5_STAR = np.ones(HARD_PITY_5 + 2, dtype=np.float64)
for _i in range(HARD_PITY_5):
    if _i <= 65:
        RATE_5_STAR[_i] = 0.008
    elif _i <= 70:
        RATE_5_STAR[_i] = 0.008 + 0.04 * (_i - 65)
    elif _i <= 75:
        RATE_5_STAR[_i] = 0.208 + 0.08 * (_i - 70)
    else:
        RATE_5_STAR[_i] = 0.608 + 0.10 * (_i - 75)

# 预计算四星单抽概率表 (1-9 抽: 6.0%，第 10 抽: 100%)
RATE_4_STAR = np.ones(HARD_PITY_4 + 2, dtype=np.float64)
RATE_4_STAR[:HARD_PITY_4] = 0.06


def load_config() -> tuple[list[str], dict[str, int], dict[str, int]]:
    """读取脚本同目录的 gacha_config.json，缺失或损坏时回退至默认配置。"""
    rate_up_4stars = DEFAULT_RATE_UP_4STARS.copy()
    standard_5stars = DEFAULT_STANDARD_5STARS.copy()
    four_stars = DEFAULT_4STARS.copy()

    config_path = Path(__file__).resolve().parent / 'gacha_config.json'
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding='utf-8'))
            if isinstance(config.get('rate_up_4stars'), list) and config['rate_up_4stars']:
                rate_up_4stars = [str(name) for name in config['rate_up_4stars']]

            if 'standard_5stars' in config:
                raw_std = config['standard_5stars']
                if isinstance(raw_std, dict) and raw_std:
                    standard_5stars = {str(k): int(v) for k, v in raw_std.items()}
                elif isinstance(raw_std, list) and raw_std:
                    standard_5stars = {str(name): -1 for name in raw_std}

            if '4stars' in config:
                raw_4 = config['4stars']
                if isinstance(raw_4, dict):
                    for k, v in raw_4.items():
                        four_stars[str(k)] = int(v)
                elif isinstance(raw_4, list):
                    for name in raw_4:
                        four_stars[str(name)] = -1
        except (OSError, ValueError, TypeError) as exc:
            print(f'[警告] 加载配置文件失败 ({exc})，将使用默认配置。')

    # 若配置只在 UP 名单中声明了新四星，补齐其未拥有状态
    for name in rate_up_4stars:
        four_stars.setdefault(name, -1)

    return rate_up_4stars, standard_5stars, four_stars


@njit(inline='always', cache=True)
def rotl(x, k):
    return (x << k) | (x >> (64 - k))


@njit(inline='always', cache=True)
def mix_seed(seed):
    seed = uint64(seed)
    seed = (seed ^ (seed >> uint64(30))) * uint64(0xBF58476D1CE4E5B9)
    seed = (seed ^ (seed >> uint64(27))) * uint64(0x94D049BB133111EB)
    return seed ^ (seed >> uint64(31))


@njit(inline='always', cache=True)
def xoroshiro128pp(s0, s1):
    result = rotl(s0 + s1, uint64(17)) + s0
    s1 ^= s0
    s0 = rotl(s0, uint64(49)) ^ s1 ^ (s1 << uint64(21))
    s1 = rotl(s1, uint64(28))
    return s0, s1, (result >> uint64(11)) * (1.0 / 9007199254740992.0)


@njit(inline='always', cache=True)
def pull_char(
    pity_5,
    pity_4,
    is_guaranteed,
    is_4star_guaranteed,
    featured_chain,
    standard_chains,
    four_star_chains,
    coral,
    num_up_4stars,
    num_total_4stars,
    num_standard_5stars,
    char_pool_other_total,
    s0,
    s1,
):
    s0, s1, r = xoroshiro128pp(s0, s1)

    # 快速路径：基础概率区间内绝大部分结果为三星
    if pity_5 < 65 and pity_4 < HARD_PITY_4 - 1 and r > 0.06:
        return pity_5 + 1, pity_4 + 1, is_guaranteed, is_4star_guaranteed, featured_chain, coral, s0, s1

    next_pity_5 = pity_5 + 1
    rate_5 = RATE_5_STAR[next_pity_5] if next_pity_5 < HARD_PITY_5 else 1.0

    # 五星判定优先级高于四星；出五星会同步重置四星 10 抽保底计数
    if r < rate_5:
        if is_guaranteed:
            is_up = True
            is_guaranteed = False
        elif r < rate_5 * 0.5:
            # 条件分布 r | r < rate_5 仍均匀，直接复用 r 省一次 RNG 调用
            is_up = False
            is_guaranteed = True
        else:
            is_up = True
            is_guaranteed = False

        if is_up:
            if featured_chain < MAX_CHAIN:
                featured_chain += 1
                coral += CORAL_5STAR
            else:
                coral += CORAL_5STAR_MAXED
        else:
            s0, s1, r_std = xoroshiro128pp(s0, s1)
            idx = int(r_std * num_standard_5stars)
            if idx >= num_standard_5stars:
                idx = num_standard_5stars - 1
            if standard_chains[idx] < MAX_CHAIN:
                standard_chains[idx] += 1
                coral += CORAL_5STAR + CORAL_5STAR_STANDARD_BONUS
            else:
                coral += CORAL_5STAR_MAXED + CORAL_5STAR_STANDARD_BONUS

        return 0, 0, is_guaranteed, is_4star_guaranteed, featured_chain, coral, s0, s1

    next_pity_4 = pity_4 + 1
    rate_4 = RATE_4_STAR[next_pity_4] if next_pity_4 < HARD_PITY_4 else 1.0

    if r < rate_4:
        norm_r = (r - rate_5) / (rate_4 - rate_5)
        if is_4star_guaranteed:
            is_up_4 = True
            is_4star_guaranteed = False
        elif norm_r >= 0.5:
            is_up_4 = True
            is_4star_guaranteed = False
        else:
            is_up_4 = False
            is_4star_guaranteed = True

        if is_up_4:
            s0, s1, r_up = xoroshiro128pp(s0, s1)
            idx = int(r_up * num_up_4stars)
            if idx >= num_up_4stars:
                idx = num_up_4stars - 1
            if four_star_chains[idx] < MAX_CHAIN:
                four_star_chains[idx] += 1
                coral += CORAL_4STAR
            else:
                coral += CORAL_4STAR_MAXED
        else:
            s0, s1, r_other = xoroshiro128pp(s0, s1)
            val = r_other * char_pool_other_total
            num_non_up_chars = num_total_4stars - num_up_4stars
            if val < num_non_up_chars:
                idx = num_up_4stars + int(val)
                if idx >= num_total_4stars:
                    idx = num_total_4stars - 1
                if four_star_chains[idx] < MAX_CHAIN:
                    four_star_chains[idx] += 1
                    coral += CORAL_4STAR
                else:
                    coral += CORAL_4STAR_MAXED
            else:
                coral += CORAL_4STAR

        return next_pity_5, 0, is_guaranteed, is_4star_guaranteed, featured_chain, coral, s0, s1

    return next_pity_5, next_pity_4, is_guaranteed, is_4star_guaranteed, featured_chain, coral, s0, s1


@njit(inline='always', cache=True)
def pull_weapon(
    pity_5,
    pity_4,
    is_4star_guaranteed,
    weapon_count,
    four_star_chains,
    coral,
    num_total_4stars,
    weapon_pool_other_total,
    s0,
    s1,
):
    s0, s1, r = xoroshiro128pp(s0, s1)

    if pity_5 < 65 and pity_4 < HARD_PITY_4 - 1 and r > 0.06:
        return pity_5 + 1, pity_4 + 1, is_4star_guaranteed, weapon_count, coral, s0, s1

    next_pity_5 = pity_5 + 1
    rate_5 = RATE_5_STAR[next_pity_5] if next_pity_5 < HARD_PITY_5 else 1.0

    # 武器池五星必为当期 UP，无大保底机制
    if r < rate_5:
        return 0, 0, is_4star_guaranteed, weapon_count + 1, coral + CORAL_5STAR, s0, s1

    next_pity_4 = pity_4 + 1
    rate_4 = RATE_4_STAR[next_pity_4] if next_pity_4 < HARD_PITY_4 else 1.0

    if r < rate_4:
        norm_r = (r - rate_5) / (rate_4 - rate_5)
        if is_4star_guaranteed:
            is_up_4 = True
            is_4star_guaranteed = False
        elif norm_r >= 0.5:
            is_up_4 = True
            is_4star_guaranteed = False
        else:
            is_up_4 = False
            is_4star_guaranteed = True

        if is_up_4:
            # 武器池 UP 四星为武器，固定产出 3 余波珊瑚
            coral += CORAL_4STAR
        else:
            s0, s1, r_other = xoroshiro128pp(s0, s1)
            val = r_other * weapon_pool_other_total
            if val < num_total_4stars:
                idx = int(val)
                if idx >= num_total_4stars:
                    idx = num_total_4stars - 1
                if four_star_chains[idx] < MAX_CHAIN:
                    four_star_chains[idx] += 1
                    coral += CORAL_4STAR
                else:
                    coral += CORAL_4STAR_MAXED
            else:
                coral += CORAL_4STAR

        return next_pity_5, 0, is_4star_guaranteed, weapon_count, coral, s0, s1

    return next_pity_5, next_pity_4, is_4star_guaranteed, weapon_count, coral, s0, s1


@njit(fastmath=True, cache=True)
def run_single_simulation(
    initial_guaranteed,
    initial_coral,
    initial_pity_5star,
    initial_pity_weapon,
    target_chain,
    target_weapon,
    initial_four_star_chains,
    initial_standard_chains,
    four_star_chains,
    num_up_4stars,
    num_total_4stars,
    num_standard_5stars,
    char_pool_other_total,
    weapon_pool_other_total,
    seed,
):
    """
    最优策略单次模拟：
    1. 抽取 1 只限定角色本体（解锁珊瑚商店兑换资格）
    2. 抽取目标数量专武（顺便积累珊瑚）
    3. 补齐剩余共鸣链，逐抽优先用 360 余波珊瑚兑换（当期最多 2 个）
    """
    s0 = mix_seed(uint64(seed))
    s1 = mix_seed(s0)

    standard_chains = np.empty(num_standard_5stars, dtype=np.int8)
    for i in range(num_standard_5stars):
        standard_chains[i] = initial_standard_chains[i]
    for i in range(num_total_4stars):
        four_star_chains[i] = initial_four_star_chains[i]

    pity_5 = initial_pity_5star
    pity_4 = 0
    is_guaranteed = initial_guaranteed
    is_4star_guaranteed = False
    featured_chain = -1

    pity_5_weapon = initial_pity_weapon
    pity_4_weapon = 0
    is_4star_weapon_guaranteed = False
    weapon_count = 0

    coral = initial_coral
    pulls = 0

    # 阶段 1：抽取本体 (0 链)
    while featured_chain < 0:
        pulls += 1
        pity_5, pity_4, is_guaranteed, is_4star_guaranteed, featured_chain, coral, s0, s1 = pull_char(
            pity_5,
            pity_4,
            is_guaranteed,
            is_4star_guaranteed,
            featured_chain,
            standard_chains,
            four_star_chains,
            coral,
            num_up_4stars,
            num_total_4stars,
            num_standard_5stars,
            char_pool_other_total,
            s0,
            s1,
        )

    # 阶段 2：抽取专武
    while weapon_count < target_weapon:
        pulls += 1
        pity_5_weapon, pity_4_weapon, is_4star_weapon_guaranteed, weapon_count, coral, s0, s1 = pull_weapon(
            pity_5_weapon,
            pity_4_weapon,
            is_4star_weapon_guaranteed,
            weapon_count,
            four_star_chains,
            coral,
            num_total_4stars,
            weapon_pool_other_total,
            s0,
            s1,
        )

    # 阶段 3：补齐角色共鸣链
    exchanged = 0
    while True:
        while exchanged < MAX_SHOP_EXCHANGES and coral >= CORAL_EXCHANGE_COST and featured_chain < target_chain:
            coral -= CORAL_EXCHANGE_COST
            featured_chain += 1
            exchanged += 1
        if featured_chain >= target_chain:
            break

        pulls += 1
        pity_5, pity_4, is_guaranteed, is_4star_guaranteed, featured_chain, coral, s0, s1 = pull_char(
            pity_5,
            pity_4,
            is_guaranteed,
            is_4star_guaranteed,
            featured_chain,
            standard_chains,
            four_star_chains,
            coral,
            num_up_4stars,
            num_total_4stars,
            num_standard_5stars,
            char_pool_other_total,
            s0,
            s1,
        )

    return pulls


@njit(parallel=True, fastmath=True, cache=True)
def run_simulations_parallel(
    n,
    initial_guaranteed,
    initial_coral,
    initial_pity_5star,
    initial_pity_weapon,
    target_chain,
    target_weapon,
    initial_four_star_chains,
    initial_standard_chains,
    num_up_4stars,
    num_total_4stars,
    char_pool_other_total,
    weapon_pool_other_total,
    base_seed,
):
    num_standard_5stars = initial_standard_chains.shape[0]
    pulls_arr = np.empty(n, dtype=np.int32)
    final_chains_arr = np.empty((n, num_total_4stars), dtype=np.int8)

    for i in prange(n):
        seed = mix_seed(uint64(i) + uint64(base_seed))
        if seed == 0:
            seed = uint64(1)
        pulls_arr[i] = run_single_simulation(
            initial_guaranteed,
            initial_coral,
            initial_pity_5star,
            initial_pity_weapon,
            target_chain,
            target_weapon,
            initial_four_star_chains,
            initial_standard_chains,
            final_chains_arr[i],
            num_up_4stars,
            num_total_4stars,
            num_standard_5stars,
            char_pool_other_total,
            weapon_pool_other_total,
            seed,
        )

    return pulls_arr, final_chains_arr


def compute_theoretical_max(
    initial_guaranteed: bool,
    initial_coral: int,
    initial_pity_5star: int,
    initial_pity_weapon: int,
    target_chain: int,
    target_weapon: int,
    initial_four_star_chains: np.ndarray,
    initial_standard_chains: np.ndarray,
    num_up_4stars: int,
) -> int:
    """
    通过确定性最坏运气路径计算理论最大抽数：
    - 每次五星吃满硬保底并重置四星计数；角色池小保底必歪且优先给未满链常驻
    - 非 UP 四星最坏可连续产出武器（固定 3 珊瑚）
    - 角色池四星大保底必给 UP 四星，优先给未满链 UP；UP 全满链时产出 8 珊瑚
    - 武器池四星 UP 为武器，每次四星最坏固定产出 3 珊瑚
    """
    std_chains = initial_standard_chains.astype(np.int16).copy()
    up_4_chains = initial_four_star_chains[:num_up_4stars].astype(np.int16).copy()

    pity_5 = initial_pity_5star
    pity_4 = 0
    is_guaranteed = initial_guaranteed
    is_4star_guaranteed = False
    featured_chain = -1

    pity_5_w = initial_pity_weapon
    pity_4_w = 0
    weapon_count = 0

    coral = initial_coral
    pulls = 0

    def step_worst_char() -> None:
        nonlocal pity_5, pity_4, is_guaranteed, is_4star_guaranteed, featured_chain, coral, pulls
        pulls += 1
        pity_5 += 1
        if pity_5 >= HARD_PITY_5:
            pity_5 = 0
            pity_4 = 0
            if is_guaranteed:
                is_guaranteed = False
                if featured_chain < MAX_CHAIN:
                    featured_chain += 1
                    coral += CORAL_5STAR
                else:
                    coral += CORAL_5STAR_MAXED
            else:
                is_guaranteed = True
                unmaxed = np.flatnonzero(std_chains < MAX_CHAIN)
                if unmaxed.size > 0:
                    std_chains[unmaxed[0]] += 1
                    coral += CORAL_5STAR + CORAL_5STAR_STANDARD_BONUS
                else:
                    coral += CORAL_5STAR_MAXED + CORAL_5STAR_STANDARD_BONUS
            return

        pity_4 += 1
        if pity_4 >= HARD_PITY_4:
            pity_4 = 0
            if is_4star_guaranteed:
                is_4star_guaranteed = False
                unmaxed_up = np.flatnonzero(up_4_chains < MAX_CHAIN)
                if unmaxed_up.size > 0:
                    up_4_chains[unmaxed_up[0]] += 1
                    coral += CORAL_4STAR
                else:
                    coral += CORAL_4STAR_MAXED
            else:
                is_4star_guaranteed = True
                coral += CORAL_4STAR

    while featured_chain < 0:
        step_worst_char()

    while weapon_count < target_weapon:
        pulls += 1
        pity_5_w += 1
        if pity_5_w >= HARD_PITY_5:
            pity_5_w = 0
            pity_4_w = 0
            weapon_count += 1
            coral += CORAL_5STAR
            continue
        pity_4_w += 1
        if pity_4_w >= HARD_PITY_4:
            pity_4_w = 0
            coral += CORAL_4STAR

    exchanged = 0
    while True:
        while exchanged < MAX_SHOP_EXCHANGES and coral >= CORAL_EXCHANGE_COST and featured_chain < target_chain:
            coral -= CORAL_EXCHANGE_COST
            featured_chain += 1
            exchanged += 1
        if featured_chain >= target_chain:
            break
        step_worst_char()

    return pulls


def prompt_int(prompt: str, min_val: int, max_val: int | None = None, default: int = 0) -> int:
    while True:
        raw = input(prompt).strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print('输入错误，请输入整数。')
            continue
        if value < min_val or (max_val is not None and value > max_val):
            bound = f'{min_val} 到 {max_val}' if max_val is not None else f'不小于 {min_val}'
            print(f'输入错误，数值必须{bound}。')
            continue
        return value


def display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ('F', 'W') else 1 for ch in text)


def format_row(*cells: tuple[str, int]) -> str:
    return ' | '.join(
        text + ' ' * max(0, width - display_width(text))
        for text, width in cells
    )


def build_and_open_chart(
    values: np.ndarray,
    counts: np.ndarray,
    cumulative_probs: np.ndarray,
    target_chain: int,
    target_weapon: int,
    average: float,
    mode_pulls: int,
    p90_pulls: int,
    max_pulls: int,
    theoretical_max: int,
) -> Path:
    font_family = 'HarmonyOS Sans SC, Microsoft YaHei, sans-serif'
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=values,
        y=counts,
        name='频率',
        marker_color='skyblue',
        opacity=0.65,
        yaxis='y1',
        hovertemplate='频率: %{y}<extra></extra>',
    ))
    fig.add_trace(go.Scatter(
        x=values,
        y=cumulative_probs,
        name='累积概率',
        line=dict(color='red', width=3),
        yaxis='y2',
        hovertemplate='累积概率: %{y:.2f}%<extra></extra>',
    ))

    def add_marker(x_val: float, label: str, color: str, y_pos: float, dash: str = 'dash') -> None:
        fig.add_vline(x=x_val, line_width=2.5, line_dash=dash, line_color=color)
        fig.add_annotation(
            x=x_val,
            y=y_pos,
            yref='paper',
            text=f'<b>{label}</b>',
            showarrow=False,
            font=dict(color=color, size=14, family=font_family),
            bgcolor='rgba(255, 255, 255, 0.9)',
            bordercolor=color,
            borderwidth=2,
            borderpad=5,
            xanchor='center',
        )

    add_marker(average, f'期望: {average:.2f}', 'orange', 1.04)
    add_marker(mode_pulls, f'众数: {mode_pulls}', 'green', 1.11)
    add_marker(p90_pulls, f'P90: {p90_pulls}', 'purple', 1.04, dash='dot')
    add_marker(max_pulls, f'模拟最大: {max_pulls}', 'black', 1.04, dash='solid')
    if max_pulls < theoretical_max:
        add_marker(theoretical_max, f'理论最大: {theoretical_max}', 'gray', 1.11, dash='solid')

    fig.update_layout(
        font=dict(family=font_family),
        margin=dict(t=140),
        title=dict(
            text=f'<b>鸣潮抽卡模拟分布</b> ({target_chain} 链角色 + {target_weapon} 把专武)',
            font=dict(size=24, family=font_family),
        ),
        xaxis=dict(title='抽数 (Pull Count)', gridcolor='rgba(0,0,0,0.1)'),
        yaxis=dict(
            title=dict(text='频率 (Frequency)', font=dict(color='steelblue')),
            tickfont=dict(color='steelblue'),
            showgrid=False,
            fixedrange=True,
        ),
        yaxis2=dict(
            title=dict(text='累积概率 (%)', font=dict(color='red')),
            tickfont=dict(color='red'),
            overlaying='y',
            side='right',
            range=[0, 105],
            showgrid=True,
            gridcolor='rgba(255, 0, 0, 0.1)',
            dtick=10,
            fixedrange=True,
        ),
        hovermode='x unified',
        template='plotly_white',
        dragmode='pan',
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(255, 255, 255, 0.85)', font=dict(size=15)),
        hoverlabel=dict(bgcolor='rgba(255, 255, 255, 0.95)', font_size=14),
    )

    chart_path = Path(tempfile.gettempdir()) / 'wuwa_gacha_chart.html'
    pio.write_html(
        fig,
        file=str(chart_path),
        config={
            'scrollZoom': True,
            'displaylogo': False,
            'responsive': True,
            'modeBarButtonsToRemove': ['select2d', 'lasso2d'],
        },
        include_plotlyjs=True,
        full_html=True,
        auto_play=False,
        validate=False,
    )
    return chart_path


def open_chart_in_browser(chart_path: Path) -> bool:
    uri = chart_path.as_uri()
    if sys.platform == 'win32':
        try:
            # Windows 上 webbrowser.open() 对 file:// 会走 .html 文件关联（可能打开编辑器而非浏览器），
            # 因此显式查询 http 协议默认浏览器直接启动。
            size = wintypes.DWORD(1024)
            browser = ctypes.create_unicode_buffer(size.value)
            result = ctypes.windll.shlwapi.AssocQueryStringW(
                0, 2, 'http', None, browser, ctypes.byref(size)
            )
            if result == 0 and browser.value:
                args = [browser.value]
                if Path(browser.value).stem.lower() in {'msedge', 'chrome', 'chromium', 'brave', 'vivaldi'}:
                    args.append('--start-maximized')
                args.append(uri)
                subprocess.Popen(args)
                return True
        except OSError:
            pass
    return webbrowser.open(uri)


def main() -> None:
    target_chain = prompt_int('请输入想要获取的限定五星角色链数 (0-6，默认0)：', 0, MAX_CHAIN, 0)
    target_weapon = prompt_int('请输入想要获取的限定五星专武数量 (0-5，默认0)：', 0, 5, 0)
    initial_guaranteed = input('下一个五星是否大保底 (y/n，默认n)：').strip().lower() == 'y'
    initial_coral = prompt_int('目前有多少余波珊瑚 (默认0)：', 0, None, 0)
    initial_pity_5star = prompt_int('角色池已垫抽数 (0-78，默认0)：', 0, HARD_PITY_5 - 1, 0)
    initial_pity_weapon = prompt_int('武器池已垫抽数 (0-78，默认0)：', 0, HARD_PITY_5 - 1, 0)

    rate_up_4stars, standard_5stars, four_stars = load_config()
    non_up_4stars = [name for name in four_stars if name not in rate_up_4stars]
    four_star_names = rate_up_4stars + non_up_4stars

    num_up_4stars = len(rate_up_4stars)
    num_total_4stars = len(four_star_names)
    char_pool_other_total = len(non_up_4stars) + CHAR_POOL_NON_UP_4STAR_WEAPONS
    weapon_pool_other_total = num_total_4stars + WEAPON_POOL_NON_UP_4STAR_WEAPONS

    initial_four_star_chains = np.array([four_stars[name] for name in four_star_names], dtype=np.int8)
    initial_standard_chains = np.array(list(standard_5stars.values()), dtype=np.int8)

    print(f'\n开始模拟抽取 {target_chain} 链角色 + {target_weapon} 把专武，模拟次数：{SIMULATION_COUNT:,}...')
    t0 = time.perf_counter()
    current_seed = int(time.time() * 1_000_000) if BASE_SEED is None else int(BASE_SEED)
    print(f'使用随机数种子：{current_seed}')

    pulls_arr, final_chains_arr = run_simulations_parallel(
        SIMULATION_COUNT,
        initial_guaranteed,
        initial_coral,
        initial_pity_5star,
        initial_pity_weapon,
        target_chain,
        target_weapon,
        initial_four_star_chains,
        initial_standard_chains,
        num_up_4stars,
        num_total_4stars,
        char_pool_other_total,
        weapon_pool_other_total,
        current_seed,
    )
    elapsed = time.perf_counter() - t0
    print(f'模拟完成，耗时：{elapsed:.4f}s')

    avg_final_chains = np.mean(final_chains_arr, axis=0)
    avg_obtained = avg_final_chains - initial_four_star_chains

    print('\n' + '=' * 68)
    print(f'{"四星角色统计 (平均值)":^60}')
    print('=' * 68)
    print(format_row(('角色名', 14), ('初始链数', 14), ('平均新增链数', 16), ('平均最终链数', 16)))
    print('-' * 68)
    for i, name in enumerate(four_star_names):
        prefix = '*' if i < num_up_4stars else ' '
        init_c = int(initial_four_star_chains[i])
        init_text = str(init_c) if init_c >= 0 else '未拥有'
        print(format_row(
            (f'{prefix}{name}', 14),
            (init_text, 14),
            (f'{avg_obtained[i]:.1f}', 16),
            (f'{avg_final_chains[i]:.1f}', 16),
        ))
    print('-' * 68)

    average = float(np.mean(pulls_arr))
    values, counts = np.unique(pulls_arr, return_counts=True)
    mode_pulls = int(values[np.argmax(counts)])
    max_pulls = int(values[-1])
    p50_pulls, p90_pulls, p95_pulls = (int(x) for x in np.percentile(pulls_arr, [50, 90, 95]))
    cumulative_probs = np.cumsum(counts) / SIMULATION_COUNT * 100.0

    theoretical_max = compute_theoretical_max(
        initial_guaranteed,
        initial_coral,
        initial_pity_5star,
        initial_pity_weapon,
        target_chain,
        target_weapon,
        initial_four_star_chains,
        initial_standard_chains,
        num_up_4stars,
    )

    try:
        chart_path = build_and_open_chart(
            values,
            counts,
            cumulative_probs,
            target_chain,
            target_weapon,
            average,
            mode_pulls,
            p90_pulls,
            max_pulls,
            theoretical_max,
        )
        print(f'交互式图表已生成：{chart_path}')
        if not open_chart_in_browser(chart_path):
            print(f'[警告] 未能自动打开默认浏览器，请手动打开：{chart_path}')
    except OSError as exc:
        print(f'[错误] 无法生成图表文件：{exc}')

    print('-' * 62)
    print(f'共经过 {SIMULATION_COUNT:,} 次模拟，{target_chain} 链限定角色 + {target_weapon} 把专武所需抽数：')
    print(f'期望抽数：{average:.2f} (约 {int(average * 160):,} 星声)')
    print(f'中位数 (P50)：{p50_pulls} (约 {p50_pulls * 160:,} 星声)')
    print(f'众数抽数：{mode_pulls} (约 {mode_pulls * 160:,} 星声)')
    print(f'90% 置信 (P90)：{p90_pulls} (约 {p90_pulls * 160:,} 星声)')
    print(f'95% 置信 (P95)：{p95_pulls} (约 {p95_pulls * 160:,} 星声)')
    print(f'模拟最大抽数：{max_pulls} (约 {max_pulls * 160:,} 星声)')
    print(f'理论最大抽数：{theoretical_max} (约 {theoretical_max * 160:,} 星声)')
    print('（注：已计入余波珊瑚 360 兑换限定共鸣链，当期最多 2 个；不折算剩余珊瑚 8:1 换抽）')
    print('-' * 62)


if __name__ == '__main__':
    main()
