import wave
import struct
import math

# Configuration for a 2-second clear audio tone (440Hz - A4 Note)
sample_rate = 44100.0
duration = 2.0  
frequency = 440.0  
num_samples = int(duration * sample_rate)

print("Generating test audio asset...")

with wave.open("test.wav", "w") as wav_file:
    # Set parameters: 1 Channel (Mono), 2 Bytes per sample (16-bit), 44.1kHz sample rate
    wav_file.setparams((1, 2, int(sample_rate), num_samples, "NONE", "not compressed"))
    
    for i in range(num_samples):
        # Generate sine wave sample
        value = int(math.sin(2 * math.pi * frequency * (i / sample_rate)) * 32767)
        data = struct.pack("<h", value)
        wav_file.writeframesraw(data)

print("Success! Created 'test.wav' in your directory.")