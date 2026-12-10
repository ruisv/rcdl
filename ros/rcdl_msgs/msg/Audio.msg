# A piece of sound: samples in [-1, 1], interleaved when there is more than one channel.
#
# RCDL's speech nodes take and give 16 kHz mono in blocks of about 100 ms, the way a
# microphone delivers it.

std_msgs/Header header    # stamp: when the first sample was captured (or made)

uint32 sample_rate
uint16 channels
float32[] samples
