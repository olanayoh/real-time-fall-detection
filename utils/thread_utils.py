# Import Libraries and Dependencies
from queue import Queue
from threading import Thread

import cv2


class FileVideoStream:
    def __init__(self, path, queueSize=1000):
        # Initialize the video stream, frame count, and stop flag
        self.stream = cv2.VideoCapture(path)
        self.length = int(self.stream.get(cv2.CAP_PROP_FRAME_COUNT))
        self.stopped = False
        # Create a queue to store frames
        self.Q = Queue(maxsize=queueSize)

    def start(self):
        # Start a thread to read frames from the video file
        t = Thread(target=self.update, args=())
        t.daemon = True
        t.start()
        return self

    def update(self):
        # Continuously read frames
        while True:
            # Read the next frame
            if self.stopped:
                return
            # Read the next frame
            if not self.Q.full():
                # Add the frame to the queue
                (grabbed, frame) = self.stream.read()
                if not grabbed:
                    self.stop()
                    return
                # Add the frame to the queue
                self.Q.put(frame)

    def read(self):
        # Return the next frame from the queue
        return self.Q.get()

    def more(self):
        # Check if more frames are available
        return self.Q.qsize() > 0

    def stop(self):
        # Stop the thread
        self.stopped = True
