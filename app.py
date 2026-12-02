import numpy as np
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID_SIZE = 64
BLOCK_SIZE = 8
CANVAS_SIZE = GRID_SIZE
NUM_HISTORY = 4
MAX_CELL = (GRID_SIZE // BLOCK_SIZE) - 1

ACTIONS = {
    0: (0, -1),
    1: (0, 1),
    2: (-1, 0),
    3: (1, 0),
}
ACTION_LABELS = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}


def draw_rect(img, gx, gy, color):
    y0, y1 = gy * BLOCK_SIZE, (gy + 1) * BLOCK_SIZE
    x0, x1 = gx * BLOCK_SIZE, (gx + 1) * BLOCK_SIZE
    img[y0:y1, x0:x1] = color


class GridWorldWithGoal:
    """Used strictly on Reset to seed initial frames; never called during NN steps."""
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.walls = [
            (2, 2), (2, 3), (2, 4),
            (5, 5), (5, 6), (6, 5),
        ]
        self.reset()

    def _random_free_cell(self, exclude):
        while True:
            cell = (
                int(self.rng.integers(0, MAX_CELL + 1)),
                int(self.rng.integers(0, MAX_CELL + 1)),
            )
            if cell not in self.walls and cell not in exclude:
                return cell

    def reset(self):
        self.player_x, self.player_y = 1, 1
        self.goal_x, self.goal_y = self._random_free_cell({(self.player_x, self.player_y)})
        return self.render()

    def step(self, action_idx):
        dx, dy = ACTIONS[action_idx]
        nx, ny = self.player_x + dx, self.player_y + dy
        if 0 <= nx <= MAX_CELL and 0 <= ny <= MAX_CELL and (nx, ny) not in self.walls:
            self.player_x, self.player_y = nx, ny
        if (self.player_x, self.player_y) == (self.goal_x, self.goal_y):
            self.goal_x, self.goal_y = self._random_free_cell({(self.player_x, self.player_y)})
        return self.render()

    def render(self):
        img = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
        for wx, wy in self.walls:
            draw_rect(img, wx, wy, (255, 0, 0))
        draw_rect(img, self.goal_x, self.goal_y, (0, 255, 0))
        draw_rect(img, self.player_x, self.player_y, (0, 255, 255))
        return img


class ActionConditionedCNN(nn.Module):
    def __init__(self, num_actions=4):
        super().__init__()
        self.num_actions = num_actions
        in_channels = 12 + num_actions

        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.out_conv = nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1)

    def make_action_maps(self, action_idx, height, width, device):
        one_hot = F.one_hot(action_idx, num_classes=self.num_actions).float()
        return one_hot.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, height, width).to(device)

    def forward(self, frames, action_idx):
        _, _, h, w = frames.shape
        action_maps = self.make_action_maps(action_idx, h, w, frames.device)
        x = torch.cat([frames, action_maps], dim=1)
        h1 = self.enc1(x)
        h2 = self.enc2(h1)
        h3 = self.enc3(h2)
        d1 = self.dec1(h3)
        d2 = self.dec2(d1)
        return self.out_conv(d2)


@st.cache_resource
def load_model(weights_path="world_goal_cnn.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActionConditionedCNN().to(device)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, device


def to_display_pil(img_uint8):
    arr = np.ascontiguousarray(img_uint8, dtype=np.uint8)
    pil_img = Image.fromarray(arr, mode="RGB")
    return pil_img.resize((448, 448), resample=Image.Resampling.NEAREST)


def init_session(seed, device):
    env = GridWorldWithGoal(seed=int(seed))
    f0 = env.reset()
    hist_np = np.stack([f0.copy() for _ in range(NUM_HISTORY)], axis=0)
    hist_tensor = (
        torch.from_numpy(hist_np)
        .permute(0, 3, 1, 2)
        .to(torch.float32)
        .div_(255.0)
        .reshape(1, NUM_HISTORY * 3, CANVAS_SIZE, CANVAS_SIZE)
        .to(device)
    )
    st.session_state.hist = hist_tensor
    st.session_state.frame_uint8 = f0
    st.session_state.step = 0
    st.session_state.last_action = "INIT"


def step_world(action_idx, model, device):
    act_t = torch.tensor([int(action_idx)], dtype=torch.long, device=device)
    with torch.no_grad():
        pred_frame = torch.sigmoid(model(st.session_state.hist, act_t))

    vis = np.clip(pred_frame.squeeze(0).permute(1, 2, 0).cpu().numpy(), 0.0, 1.0)
    st.session_state.frame_uint8 = (vis * 255).astype(np.uint8)
    st.session_state.hist = torch.cat([st.session_state.hist[:, 3:, :, :], pred_frame], dim=1)
    st.session_state.step += 1
    st.session_state.last_action = ACTION_LABELS[int(action_idx)]


st.set_page_config(page_title="Neural World Model HUD", page_icon="🧠", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #0d1b2a 0%, #070b12 65%);
        color: #e6f1ff;
    }
    .hud-card {
        background: rgba(17, 29, 48, 0.72);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 16px 18px;
        backdrop-filter: blur(10px);
        margin-bottom: 14px;
    }
    .hud-title {
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: 0.4px;
        color: #7dd3fc;
        margin-bottom: 4px;
    }
    .hud-sub {
        font-size: 0.9rem;
        color: #94a3b8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hud-card">
        <div class="hud-title">NEURAL WORLD MODEL // AUTOREGRESSIVE GRID ENGINE</div>
        <div class="hud-sub">Action-Conditioned CNN (<code>world_goal_cnn.pt</code>) generating 64×64 frames step-by-step with zero physics/engine calls during play.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model, device = load_model("world_goal_cnn.pt")
except FileNotFoundError:
    st.error("`world_goal_cnn.pt` was not found in the working directory. Run the training cell first so the weights file exists.")
    st.stop()

if "hist" not in st.session_state:
    init_session(seed=42, device=device)

left_col, right_col = st.columns([1.15, 1.0], gap="large")

with left_col:
    st.markdown('<div class="hud-card">', unsafe_allow_html=True)
    st.image(to_display_pil(st.session_state.frame_uint8), caption="Live CNN Output (448×448 Nearest)", use_container_width=False)
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="hud-card">', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Step", st.session_state.step)
    m2.metric("Last Action", st.session_state.last_action)
    m3.metric("Device", str(device).upper())
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="hud-card">', unsafe_allow_html=True)
    st.markdown("**World Seed & Reset**")
    seed_val = st.number_input("Initial Seed", min_value=0, max_value=999999, value=42, step=1)
    if st.button("🔄 Reset World", use_container_width=True):
        init_session(seed=seed_val, device=device)
        st.rerun()

    st.markdown("**Directional Controls**")
    _, up_c, _ = st.columns([1, 1, 1])
    with up_c:
        if st.button("⬆️ UP", use_container_width=True):
            step_world(0, model, device)
            st.rerun()

    c_left, c_down, c_right = st.columns([1, 1, 1])
    with c_left:
        if st.button("⬅️ LEFT", use_container_width=True):
            step_world(2, model, device)
            st.rerun()
    with c_down:
        if st.button("⬇️ DOWN", use_container_width=True):
            step_world(1, model, device)
            st.rerun()
    with c_right:
        if st.button("➡️ RIGHT", use_container_width=True):
            step_world(3, model, device)
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)
