# Robo Energy Hunt

A small MuJoCo game: steer a biped robot around a room, collect 5 of 8 batteries before your energy runs out, then reach the golden goal at (7.5, 7.5).

The legs are animated by a CPG (central pattern generator) with PD joint control. The torso's position and orientation are set directly by the script each step, so this is a game with scripted locomotion, not a physically balanced walking controller.

## Setup

    pip install -r requirements.txt
    python robo_energy_hunt.py        # optional speed: python robo_energy_hunt.py 1.5

On macOS, run it with `mjpython` instead of `python`.

`biped.xml` must be in the folder you run the script from.

## Controls

Click inside the MuJoCo window. Tap a key to start moving and tap it again to stop.

| Key | Action |
| --- | --- |
| W / Up, S / Down | Forward, backward |
| A / Left, D / Right | Sidestep |
| Q, E | Turn |
| Space | Stop |
| R | Restart |
