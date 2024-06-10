# import the necessary packages
import datetime


class FPS:
    def __init__(self):
        # Initialize the start time, end time, and total number of frames
        self._start = None
        self._end = None
        self._numFrames = 0

    def start(self):
        # Start the timer
        self._start = datetime.datetime.now()
        return self

    def stop(self):
        # Stop the timer
        self._end = datetime.datetime.now()

    def update(self):
        # Increment the number of frames processed
        self._numFrames += 1

    def elapsed(self):
        # Calculate the total elapsed time in seconds
        return (self._end - self._start).total_seconds()

    def fps(self):
        # Calculate the frames per second
        return self._numFrames / self.elapsed()
