# This is a sample Python script.
import numpy as np

import map_generator


# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.
import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go

from map_data import TerrainMap
from path_algorithm import a_star_search


# Helper to build terrain image
def build_terrain_figure(terrain_array: np.ndarray, height_array: np.ndarray, start=None, goal=None, path=None):
    name_map = {0: "Water", 1: "Plains", 2: "Mountains", 3: "Snowy Tops"}

    # Normalize heights to [0, 1]
    hmin, hmax = np.min(height_array), np.max(height_array)
    norm_height = (height_array - hmin) / (hmax - hmin + 1e-9)

    base_colors = {
        0: np.array([0, 0, 255]),
        1: np.array([34, 139, 34]),
        2: np.array([139, 69, 19]),
        3: np.array([255, 255, 255])
    }

    rgb_array = np.zeros((terrain_array.shape[0], terrain_array.shape[1], 3), dtype=np.uint8)
    hover_text = np.empty(terrain_array.shape, dtype=object)

    for y in range(terrain_array.shape[0]):
        for x in range(terrain_array.shape[1]):
            t = int(terrain_array[y, x])
            base = base_colors[t].astype(float)
            brightness = 0.6 + 0.4 * norm_height[y, x]
            color = np.clip(base * brightness, 0, 255)
            rgb_array[y, x] = color
            hover_text[y, x] = f"{name_map[t]}<br>Height: {height_array[y, x]:.1f}"

    fig = go.Figure(go.Image(z=rgb_array))
    fig.update_traces(
        hovertemplate="x: %{x}, y: %{y}, %{customdata}<extra></extra>",
        customdata=hover_text
    )
    fig.update_layout(
        title="Terrain Map",
        yaxis_autorange=True,
        clickmode="event+select"
    )

    # Add start point
    if start:
        fig.add_trace(go.Scatter(x=[start[0]], y=[start[1]],
                                 mode="markers", marker=dict(size=10, color="green"),
                                 name="Start"))
    # Add goal point
    if goal:
        fig.add_trace(go.Scatter(x=[goal[0]], y=[goal[1]],
                                 mode="markers", marker=dict(size=10, color="red"),
                                 name="Goal"))
    # Add path
    if path:
        xs, ys = zip(*path)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="yellow"), name="Path"))
    if start and goal and not path:
        # Overlay a red X at the goal if unreachable
        fig.add_trace(go.Scatter(
            x=[goal[0]], y=[goal[1]],
            mode="markers+text",
            marker=dict(color="red", size=10, symbol="x"),
            text=["Unreachable"],
            textposition="top center",
            name="No Path"
        ))

    return fig

# Application
W, H = 300, 300
tm = map_generator.generate_map(W, H, 42)
clicks = []

app = dash.Dash(__name__)
app.layout = html.Div([
    html.H3("Terrain Map Pathfinding"),

    # Controls
    html.Div([
        html.Label("Seed:"),
        dcc.Slider(id="seed-slider", min=1, max=1000, step=1, value=42,
                   tooltip={"always_visible": True}),
        html.Button("Generate Map", id="generate-btn", n_clicks=0)
    ], style={"margin": "20px"}),

    # Graph
    dcc.Graph(id="terrain-map", figure=build_terrain_figure(tm.terrain, tm.heights)),

    # Status output
    html.Div(id="output")
])

@app.callback(
    Output("terrain-map", "figure"),
    Output("output", "children"),
    Input("generate-btn", "n_clicks"),
    Input("terrain-map", "clickData"),
    State("seed-slider", "value"),
    State("terrain-map", "figure"),
    prevent_initial_call=False
)
def generate_or_handle_click(n_clicks, clickData, seed_val, fig_state):
    global clicks, tm

    triggered = dash.ctx.triggered
    if not triggered:
        # initial page load: render current map
        return build_terrain_figure(tm.terrain, tm.heights), "Ready. Click 'Generate Map' or click on the map."

    trigger_id = triggered[0]["prop_id"].split(".")[0]

    # If generate button triggered
    if trigger_id == "generate-btn":
        # regenerate map with seed_val, reset clicks
        clicks = []
        tm = map_generator.generate_map(W, H, seed_val)
        fig = build_terrain_figure(tm.terrain, tm.heights)
        return fig, f"Map regenerated: {W}x{H}, seed={seed_val}"

    # If a click on the terrain map triggered
    if trigger_id == "terrain-map":
        # guard: no map
        if tm is None:
            return go.Figure(), "Please generate a map first."

        # If no clickData (shouldn't happen if triggered), return state
        if clickData is None:
            return fig_state, "Click on the map to select start and goal."

        # extract coordinates (display coords)
        try:
            x = int(clickData["points"][0]["x"])
            y = int(clickData["points"][0]["y"])
        except Exception:
            return fig_state, "Couldn't read click coordinates."

        clicks.append((x, y))

        # first click => start
        if len(clicks) == 1:
            return build_terrain_figure(tm.terrain, tm.heights, start=clicks[0]), f"Start set at {clicks[0]}"

        # second click => run A*
        elif len(clicks) == 2:
            start, goal = clicks
            start_pixel = tm.get_pixel(start[0], start[1])
            goal_pixel = tm.get_pixel(goal[0], goal[1])

            path_pixels = a_star_search(start_pixel, goal_pixel, tm)
            tm.reset_pathfinding_fields()  # clean A* state

            # reset clicks for next selection
            clicks = []

            if path_pixels:
                path = [(p.x, p.y) for p in path_pixels]
                return (
                    build_terrain_figure(tm.terrain, tm.heights, start=start, goal=goal, path=path),
                    f"✅ Path found from {start} to {goal}, length={len(path)}"
                )
            else:
                return (
                    build_terrain_figure(tm.terrain, tm.heights, start=start, goal=goal, path=None),
                    f"❌ No path found from {start} to {goal}"
                )

        else:
            clicks = []
            return build_terrain_figure(tm.terrain, tm.heights), "Reset. Click again for start."

    # fallback
    return build_terrain_figure(tm.terrain, tm.heights), "Unhandled event"



if __name__ == "__main__":
    app.run(debug=True)
