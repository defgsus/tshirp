# tshirp - modular audio synthesis in python

This is a library for modular audio synthesis through definition of simple nodes that are connected in a modular way. The nodes get compiled to machine code using the [numba](https://github.com/numba/numba) library.

[![justforfunnoreally.dev badge](https://img.shields.io/badge/justforfunnoreally-dev-9ff)](https://justforfunnoreally.dev) [![Tests](https://github.com/defgsus/tshirp/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/defgsus/tshirp/actions/workflows/tests.yml)

It requires **Python 3.13+**, mainly because of annotation business.

## Examples

Play one second of a 100Hz sine wave:


```python
import time
from tshirp import *

node = Sin(freq=100.)

with AudioEngine(node):
    time.sleep(1)
```

or just generate the numpy array:


```python
engine = AudioEngine(node, sample_rate=44100)
array = engine.generate(44100)
array.shape, array.dtype
```




    ((1, 44100), dtype('float32'))




    
![png](docs/img/output_6_0.png)
    


Nodes can be combined with math operators, and all float or int parameters can be nodes as well. Below, an oscillator's frequency sweeps between 100 and 300Hz and the output is multiplied with an attack/decay envelope:


```python
node = Sin(freq=Sin(4.) * 100. + 200.) * AttackDecay(0.1, 1., exp=4)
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

    51,382,523 samples/sec = 1,165 x realtime


The compiled kernels can render multiple channels at once, and note-on/off events are automatically assigned to the oldest used channel. The events are scheduled into the future by absolute seconds (float) or absolute sample position (int):


```python
node = (
    Saw(
        # set frequency from note-on event
        freq=NoteFreq(),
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
    Sin(50 + 200*AttackDecay(0.01, .3, trigger=NoteOn())) 
        * AttackDecay(0.01, 2., exp=4, trigger=NoteOn()),
    FilterBP(Noise(), 1000.) * AttackDecay(0.01, 1., exp=7, trigger=NoteOn()),
    FilterBP(Noise(), 4000.) * AttackDecay(0.001, .1, exp=7,trigger=NoteOn()),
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

### Building new AudioNodes

All nodes derive from `AudioNode`. The code for the audio kernel is specified in the `__call__` method. It is never directly called but instread parsed with python's AST parser and then inlined into the kernel. All parameter and state variables are replaced and the node's id is added to the name. 

States--the values you want to reuse in the next sample calculation--must be annotated in the class with the `State` type and initialized in the constructor. They can be of type float, int or numpy ndarray.


```python
class MyNode(AudioNode):
    # annotate all constructor parameters
    param: Parameter
    # annotate all state variables
    state: State
    
    def __init__(self, param: AudioNode | float = 100.):
        super().__init__()
        # initialize parameter values
        self.param = param
        # initialize state values
        self.state = 0.

    def __call__(self):
        # self.sample_rate is just a convenience attribute to make the code-checker happy
        # it will later be a variable inside the kernel function
        self.state = np.sin(self.state + self.param / self.sample_rate)
        # local variables can be used freely
        f = self.state * self.state
        # writing to self.output stores the value for other nodes or the audio output
        self.output = f

# parameters can be ints, floats or other AudioNodes
node = MyNode(100 + MyNode(200))

# dump the kernel code
from tshirp.compiler import get_kernel_code
print(get_kernel_code(node).code)
```

    import numpy
    import numpy as np
    import numpy.typing as npt
    from numba import njit
    
    AudioArray = npt.NDArray[np.float32]
    IntArray = npt.NDArray[np.int64]
    
    
    
    @njit(cache=True, fastmath=True)
    def kernel(
        output: AudioArray, 
        state_f32: AudioArray, 
        state_i64: IntArray, 
        notes: AudioArray,
        controls: AudioArray,
        frame_start_sample: int,
        sample_rate: int
    ):
        num_channels, num_frames = output.shape
        for channel in range(num_channels):
            state_1 = state_f32[channel, 0]
            state_3 = state_f32[channel, 1]
            for frame in range(num_frames):
                current_sample = frame_start_sample + frame;
                current_second = current_sample / sample_rate;
    
                # MyNode 1
                state_1 = np.sin(state_1 + 200 / sample_rate)
                f = state_1 * state_1
                output_1 = f
    
                # Op2Node 2
                output_2 = 100 + output_1
    
                # MyNode 3
                state_3 = np.sin(state_3 + output_2 / sample_rate)
                f = state_3 * state_3
                output_3 = f
    
                # final output
                output[channel, frame] = output_3
            state_f32[channel, 0] = state_1
            state_f32[channel, 1] = state_3


The kernel calculates one sample block at a time. The size is defined with `AudioEngine(block_size=...)`. State variables are pulled from multi-channel arrays and stored back after the channel block has been processed. Parameter variables are replaced with constant values or the output variable of another AudioNode.

Please note that method calls inside the `__call__` method are only allowed to `self` and only without any parameters or return values. The called method's body will be inlined as well, so you have access to preceding local variables and local variables inside the method are available after the call. This is useful to subclass nodes and specialize bits of functionality. 


```python
class MyNode(AudioNode):

    def __call__(self):
        f = np.random.uniform(-1., 1.)
        self.calc_ff()
        self.output = ff
        
    def calc_ff(self):
        ff = f * f

print(get_kernel_code(MyNode()).code)
```

    import numpy
    import numpy as np
    import numpy.typing as npt
    from numba import njit
    
    AudioArray = npt.NDArray[np.float32]
    IntArray = npt.NDArray[np.int64]
    
    
    
    @njit(cache=True, fastmath=True)
    def kernel(
        output: AudioArray, 
        state_f32: AudioArray, 
        state_i64: IntArray, 
        notes: AudioArray,
        controls: AudioArray,
        frame_start_sample: int,
        sample_rate: int
    ):
        num_channels, num_frames = output.shape
        for channel in range(num_channels):
    
            for frame in range(num_frames):
                current_sample = frame_start_sample + frame;
                current_second = current_sample / sample_rate;
    
                # MyNode 4
                f = np.random.uniform(-1.0, 1.0)
                ff = f * f
                output_4 = ff
    
                # final output
                output[channel, frame] = output_4


### Render README.md and documentation:
```
pip install -r docs/notebooks/requirements.txt

python docs/notebooks/export.py
# use -e to execute the notebooks before exporting them
```
