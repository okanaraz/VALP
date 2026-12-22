"""Frames for the car-parking task, drawn with OpenCV."""

import numpy as np

import cv2

from hrl.envs.car_park_final import CarParkFinalEnv

__all__ = ["CarParkRasterizer", "CarParkFinalRasterEnv"]


# Fractional bits of cv2's fixed-point coordinates.
_SHIFT = 4
_SUBPX = 1 << _SHIFT

#: Frame width in pixels; the height follows the view's aspect ratio.
_FRAME_WIDTH = 480

#: Frames are drawn at this multiple of their size, then downsampled.
_SUPERSAMPLE = 2

#: Margin around the view extent, in metres.
_VIEW_PAD = 0.75


def _rgb(color):
    """``"#rrggbb"`` to an ``(r, g, b)`` tuple of ints."""
    text = str(color).lstrip("#")
    if len(text) != 6:
        raise ValueError(f"palette colours must be '#rrggbb', got {color!r}")
    return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4))


def _rot(points, angle):
    """Rotate ``(..., 2)`` points about the origin."""
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    return np.asarray(points, dtype=np.float64) @ rot.T


def _rect(x0, y0, x1, y1):
    """The four corners of an axis-aligned rectangle, counter-clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


class CarParkRasterizer:
    """Draws a `CarParkFinalEnv`'s current pose and goal into a uint8 RGB frame."""

    def __init__(self, env):
        self.env = env
        self._background = None
        self._geometry_key = None
        self._palette_rgb = None

    # ------------------------------------------------------------------
    # View transform
    # ------------------------------------------------------------------
    def _resolve_view(self):
        """Set the view box, the frame size and the metres-to-pixels scale."""
        env = self.env
        x0, x1, y0, y1 = env._view_extent()
        pad = _VIEW_PAD
        self.x0, self.x1 = x0 - pad, x1 + pad
        self.y0, self.y1 = y0 - pad, y1 + pad

        span_x, span_y = self.x1 - self.x0, self.y1 - self.y0
        self.frame_width = _FRAME_WIDTH
        self.frame_height = max(1, int(round(_FRAME_WIDTH * span_y / span_x)))
        self.canvas_width = self.frame_width * _SUPERSAMPLE
        self.canvas_height = self.frame_height * _SUPERSAMPLE
        self.scale = self.canvas_width / span_x

    def _px(self, points):
        """World metres to cv2 fixed-point pixels, y flipped (world up, image down)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        out = np.empty_like(pts)
        out[:, 0] = (pts[:, 0] - self.x0) * self.scale
        out[:, 1] = (self.y1 - pts[:, 1]) * self.scale
        return np.rint(out * _SUBPX).astype(np.int32)

    def _thickness(self, width_pt):
        """A line width in points, in supersampled pixels (at least one)."""
        return max(1, int(round(
            width_pt * (self.frame_width / 800.0) * _SUPERSAMPLE)))

    @staticmethod
    def _point(fixed_xy):
        """One fixed-point coordinate as the tuple cv2's point arguments want."""
        return (int(fixed_xy[0]), int(fixed_xy[1]))

    # ------------------------------------------------------------------
    # Primitives
    # ------------------------------------------------------------------
    def _fill(self, img, points, color, alpha=1.0):
        """Fill a convex world-space polygon, optionally blended."""
        pts = self._px(points)
        if alpha >= 1.0:
            cv2.fillConvexPoly(img, pts, color, lineType=cv2.LINE_8, shift=_SHIFT)
            return
        lo, hi = pts.min(axis=0) // _SUBPX, pts.max(axis=0) // _SUBPX + 1
        x0 = int(np.clip(lo[0], 0, img.shape[1]))
        y0 = int(np.clip(lo[1], 0, img.shape[0]))
        x1 = int(np.clip(hi[0], 0, img.shape[1]))
        y1 = int(np.clip(hi[1], 0, img.shape[0]))
        if x1 <= x0 or y1 <= y0:
            return
        roi = img[y0:y1, x0:x1]
        overlay = roi.copy()
        cv2.fillConvexPoly(
            overlay, pts - np.array([x0, y0], dtype=np.int32) * _SUBPX,
            color, lineType=cv2.LINE_8, shift=_SHIFT)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

    def _line(self, img, p0, p1, color, width_pt=1.0):
        pts = self._px([p0, p1])
        cv2.line(img, self._point(pts[0]), self._point(pts[1]), color,
                 thickness=self._thickness(width_pt), lineType=cv2.LINE_8,
                 shift=_SHIFT)

    def _outline(self, img, points, color, width_pt=1.0):
        """The closed outline of a world-space polygon."""
        cv2.polylines(img, [self._px(points)], True, color,
                      thickness=self._thickness(width_pt), lineType=cv2.LINE_8,
                      shift=_SHIFT)

    def _dashed_line(self, img, p0, p1, color, width_pt=1.0, dash=0.6, gap=0.6):
        """A dashed world-space segment, ``dash`` metres on and ``gap`` metres off."""
        p0 = np.asarray(p0, dtype=np.float64)
        p1 = np.asarray(p1, dtype=np.float64)
        length = float(np.linalg.norm(p1 - p0))
        if length <= 0.0 or dash <= 0.0:
            return
        direction = (p1 - p0) / length
        stride = dash + max(gap, 1e-6)  # a zero gap would never terminate
        travelled = 0.0
        while travelled < length:
            end = min(travelled + dash, length)
            self._line(img, p0 + direction * travelled, p0 + direction * end,
                       color, width_pt=width_pt)
            travelled += stride

    def _dashed_outline(self, img, points, color, width_pt=1.0, dash=0.35, gap=0.22):
        """Dash the closed outline of a polygon."""
        pts = np.asarray(points, dtype=np.float64)
        for i in range(len(pts)):
            self._dashed_line(img, pts[i], pts[(i + 1) % len(pts)], color,
                              width_pt=width_pt, dash=dash, gap=gap)

    def _dot(self, img, xy, color, radius_pt=2.0):
        cv2.circle(img, self._point(self._px(xy)[0]),
                   max(1, self._thickness(radius_pt)), color, thickness=-1,
                   lineType=cv2.LINE_8, shift=_SHIFT)

    # ------------------------------------------------------------------
    # The static scene
    # ------------------------------------------------------------------
    def _current_geometry_key(self):
        """Everything the cached background depends on."""
        env = self.env
        return (
            env.maze_width, env.maze_height, env.wall_thickness,
            env.area_x, env.start_area_width, env.start_area_height,
            env._corridor_bounds(), env._centerline_points(),
            tuple(sorted(env.palette.items())),
        )

    def _build_background(self):
        """Rasterise the static scene: wall, ground, goal corridor, markings, start pad."""
        self._resolve_view()
        env = self.env
        pal = {name: _rgb(value) for name, value in env.palette.items()}
        wt = env.wall_thickness
        _, _, corridor_ymin, corridor_ymax = env._corridor_bounds()
        _, center_y, road_xmax = env._centerline_points()
        sx0, sx1, sy0, sy1 = env._start_area_bounds()
        road_xmin = env.area_x

        img = np.empty((self.canvas_height, self.canvas_width, 3), dtype=np.uint8)
        img[:] = 255

        self._fill(img, _rect(-wt, -wt, env.maze_width + wt, env.maze_height + wt),
                   pal["curb"])
        self._fill(img, _rect(0.0, 0.0, env.maze_width, env.maze_height), pal["ground"])
        self._fill(img, _rect(road_xmin, corridor_ymin, road_xmax, corridor_ymax),
                   pal["asphalt"])

        for edge_y in (corridor_ymin, corridor_ymax):
            self._line(img, (road_xmin, edge_y), (road_xmax, edge_y), pal["lane"],
                       width_pt=1.1)
        self._dashed_line(img, (road_xmin, center_y), (road_xmax, center_y),
                          pal["lane"], width_pt=1.4, dash=0.55, gap=0.55)

        # Start pad: translucent fill, 45-degree hatch and outline.
        self._fill(img, _rect(sx0, sy0, sx1, sy1), pal["start_zone"], alpha=0.35)
        pad_w, pad_h = sx1 - sx0, sy1 - sy0
        offset, spacing = -pad_h, 0.55
        while offset < pad_w:
            p0 = (max(sx0, sx0 + offset), sy0 + max(0.0, -offset))
            p1 = (min(sx1, sx0 + offset + pad_h), sy0 + min(pad_h, pad_w - offset))
            if p1[0] > p0[0]:
                self._line(img, p0, p1, pal["lane"], width_pt=0.7)
            offset += spacing
        for corner_a, corner_b in (((sx0, sy0), (sx1, sy0)), ((sx1, sy0), (sx1, sy1)),
                                   ((sx1, sy1), (sx0, sy1)), ((sx0, sy1), (sx0, sy0))):
            self._line(img, corner_a, corner_b, pal["lane"], width_pt=1.0)

        self._background = img
        self._geometry_key = self._current_geometry_key()
        self._palette_rgb = pal

    def _ensure_background(self):
        if self._background is None or self._geometry_key != self._current_geometry_key():
            self._build_background()

    # ------------------------------------------------------------------
    # The car
    # ------------------------------------------------------------------
    def _footprint(self, x, y, theta, length, width):
        """The car body: the footprint `_check_collision` tests."""
        return self.env._to_world(
            _rect(0.0, -width / 2.0, length, width / 2.0), (x, y), theta)

    def _draw_car(self, img, x, y, theta, delta, *, ghost):
        """The car, or with ``ghost`` the goal pose."""
        env = self.env
        pal = self._palette_rgb
        L, W = float(env.car_length), float(env.car_width)

        def world(local):
            return env._to_world(local, (x, y), theta)

        body = self._footprint(x, y, theta, L, W)

        if ghost:
            # Translucent body, dashed outline and heading arrow.
            self._fill(img, body, pal["goal"], alpha=0.30)
            self._dashed_outline(img, body, pal["goal_edge"], width_pt=1.5)
            shaft_w = 0.07 * W
            head_l = 0.22 * L
            tail_x, tip_x = 0.28 * L, 0.78 * L
            self._fill(img, world(_rect(tail_x, -shaft_w / 2.0, tip_x - head_l,
                                        shaft_w / 2.0)), pal["goal_edge"])
            self._fill(img, world(np.array([
                [tip_x - head_l, -0.17 * W],
                [tip_x, 0.0],
                [tip_x - head_l, 0.17 * W],
            ])), pal["goal_edge"])
            self._dot(img, (x, y), pal["goal_edge"], radius_pt=2.2)
            return

        self._fill(img, body, pal["car"])
        self._outline(img, body, pal["car_edge"], width_pt=1.2)
        self._fill(img, world(_rect(0.30 * L, -0.34 * W, 0.72 * L, 0.34 * W)),
                   pal["cabin"])
        self._fill(img, world(_rect(0.54 * L, -0.26 * W, 0.68 * L, 0.26 * W)),
                   pal["window"])

        # Wheels, the front pair turned by the steering angle `(pi/4) * delta`.
        steer = np.pi / 4 * float(np.clip(delta, -1.0, 1.0))
        wheel_l, wheel_w = 0.20 * L, 0.11 * W
        sweep = (wheel_l * np.sin(np.pi / 4) + wheel_w * np.cos(np.pi / 4)) / 2.0
        local_wheel = _rect(-wheel_l / 2.0, -wheel_w / 2.0, wheel_l / 2.0, wheel_w / 2.0)
        for axle_x, wheel_angle in ((wheel_l / 2.0, 0.0), (L - wheel_l / 2.0, steer)):
            for side in (-1.0, 1.0):
                hub = np.array([axle_x, side * (W / 2.0 - sweep)])
                self._fill(img, world(_rot(local_wheel, wheel_angle) + hub), pal["wheel"])

        # Headlights and rear bumper.
        for side in (-1.0, 1.0):
            self._fill(img, world(_rect(
                L - 0.09 * L, side * 0.32 * W - 0.11 * W,
                L - 0.02 * L, side * 0.32 * W + 0.11 * W)), pal["headlight"])
        self._fill(img, world(_rect(0.01 * L, -0.40 * W, 0.08 * L, 0.40 * W)),
                   pal["cabin"])

        # Rear axle.
        self._dot(img, (x, y), pal["lane"], radius_pt=2.2)

    # ------------------------------------------------------------------
    # Frames
    # ------------------------------------------------------------------
    def frame(self):
        """An ``(H, W, 3)`` uint8 RGB frame of the env's current pose and goal."""
        self._ensure_background()
        img = self._background.copy()
        env = self.env

        if getattr(env, "goal", None) is not None:
            goal = np.asarray(env.goal, dtype=np.float64)
            self._draw_car(
                img, float(goal[0]), float(goal[1]),
                float(np.arctan2(goal[3], goal[2])), float(goal[5]), ghost=True)

        if getattr(env, "state", None) is not None:
            x, y, theta, _, delta = (float(v) for v in env.state)
            self._draw_car(img, x, y, theta, delta, ghost=False)

        return cv2.resize(img, (self.frame_width, self.frame_height),
                          interpolation=cv2.INTER_AREA)


class CarParkFinalRasterEnv(CarParkFinalEnv):
    """`CarParkFinalEnv` whose ``render()`` returns a :class:`CarParkRasterizer` frame."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rasterizer = None

    @property
    def rasterizer(self):
        """The rasteriser, built on first use."""
        if self._rasterizer is None:
            self._rasterizer = CarParkRasterizer(self)
        return self._rasterizer

    def render(self):
        return self.rasterizer.frame()

    def close(self):
        self._rasterizer = None
        super().close()
