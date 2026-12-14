# tshirp - modular audio synthesis in python

This is a library for modular audio synthesis through definition of simple nodes that are connected in a modular way. The nodes get compiled to machine code using the [numba](https://github.com/numba/numba) library.

[![justforfunnoreally.dev badge](https://img.shields.io/badge/justforfunnoreally-dev-9ff)](https://justforfunnoreally.dev)

## Examples

Play one second of a 100Hz sine wave:


```python
import time
from tshirp import *

node = Oscillator(freq=100.)

with AudioEngine(node):
    time.sleep(1)
```

or just generate the numpy array:


```python
engine = AudioEngine(node, sample_rate=44100)
array = engine.generate(44100)
array.shape, array.dtype
```




    ((44100, 1), dtype('float32'))




    
![png](docs/img/output_6_0.png)
    


Nodes can be combined with math operators, and all float or int parameters can be nodes as well. Below, an oscillator's frequency sweeps between 100 and 300Hz and the output is multiplied with an attack/decay envelope:


```python
node = Oscillator(freq=Oscillator(4.) * 100. + 200.) * AttackDecay(0.1, 1., exp=4)
with AudioEngine(node):
    time.sleep(1.1)
```


    
![png](docs/img/output_9_0.png)
    


All nodes work on a sample-by-sample basis. But compiling them with numba makes them pretty fast.


```python
start_time = time.time()
engine.generate(1_000_000)
took_time = time.time() - start_time
sps = int(1_000_000 / took_time)
print(f"{sps:,} samples/sec = {int(sps/engine.sample_rate):,} x realtime")
```

    21,372,685 samples/sec = 484 x realtime


The compiled kernels can render multiple channels at once, and note-on/off events are automatically assigned to the oldest used channel. The events are scheduled into the future by absolute seconds (float) or absolute sample position (int):


```python
node = (
    Oscillator(
        # set frequency from note-on event
        freq=NoteFreq(),
        waveform="saw",
    ) 
    # trigger envelope by note-on event
    * AttackDecay(0.1, 2., trigger=NoteOn())
    * .3
)
# create engine with 3 polyphonic channels
engine = AudioEngine(node, num_channels=3)
# schedule note-on events every 0.2 seconds
engine.note_on(0.0, 48)
engine.note_on(0.2, 50)
engine.note_on(0.4, 52)

with engine:
    time.sleep(2)
```

`AudioEngine` can handle multiple nodes at once. Note-on events are sent to each node individually via `node_idx` parameter:


```python
pattern = [
    "x.......x.x.....",
    "....x.......x..x",
    "x.x.x.x.x.x.x.x.",
]
nodes = [
    Oscillator(50 + 200*AttackDecay(0.01, .3, trigger=NoteOn())) 
        * AttackDecay(0.01, 2., exp=4, trigger=NoteOn()),
    FilterBandpass(Noise(), 1000.) * AttackDecay(0.01, 1., exp=7, trigger=NoteOn()),
    FilterBandpass(Noise(), 4000.) * AttackDecay(0.001, .1, exp=7,trigger=NoteOn()),
]
engine = AudioEngine(*nodes)
for node_idx, line in enumerate(pattern):
    for i, n in enumerate(line * 2):
        if n == "x":
            engine.note_on(i / 10., 64, node_idx=node_idx)
with engine:
    time.sleep(6.5)
```


    
![png](docs/img/output_16_0.png)
    


## Development

Render README.md and documentation:
```
pip install -r docs/notebooks/requirements.txt

python docs/notebooks/export.py
# use -e to execute the notebooks before exporting them
```
