from enum import Enum


class State(Enum):
    INITIALIZING = 1
    CALIBRATING = 2
    RUNNING = 3
    PAUSED = 4
    EXITING = 5
