# Terrain Generator and Pathfinder MVP

This is a sample terrain generator and pathfinder application.

## Prerequisites

Make sure you have Python installed (version 3.7+ recommended). You also need Flask:

```bash
pip install flask
```
## Running the App

To start the application, open a terminal in the project directory and run:

```bash
python main.py
```
You might need to install some missing dependencies.
```bash
pip install ...
```

After running the command, you should see output like:

```csharp
Dash is running on http://127.0.0.1:8050/ 
```

Click on the link or navigate on the browser to that address.

## Using the interface

### Terrain generation

By default, the terrain generator uses a seed of 42 and other presets for the:
- dimensions (width / height of map)
- terrain type distributions across the map
- brownian motion parameters

You can adjust the seed with a slider and regenerate the map as you wish (though terrain behavior gets quite strange for large seeds).

Hovering over a pixel display x-y coordinates, terrain type, and height (z-axis).

The color variation is an indication of height: lower points are darker, higher points are lighter.

Note: if you wish to adjust the parameters above, you may modify lines:
- 84 in main.py contains the base width and height of the map
- 15-18 in map_generator.py, you can modify thresholds for water vs continent and plains vs mountain distributions (lowering the two makes water rarer, and mountains more common, respectively)
- 242-258 in map_generator.py lets you play with terrain altitude generation for different terrain types (comments explain how parameters should influence it)
### Path finding

Click on the map twice to select starting and destination points as prompted (if they do not appear, you may have to click again).

While the app is computing a solution, the starting point will go from a bright to a dim green.

If a path exists between the two points, a yellow path will appear between the two.

If there is none, a red cross will appear at the destination and a message appears to indicate this.

### Known issues / Further Improvements

- For some reason, when selecting start / end points the map gets shifted. Regenerating the map resets this.
- A further extension would include 3d rendering. Note that each pixel has a custom height and this is taken into account when computing the path
- In principle, adding other terrain types is easy. For instance: deserts (same elevation oscillations as plains) or mountain lakes (high-altitude water bodies)