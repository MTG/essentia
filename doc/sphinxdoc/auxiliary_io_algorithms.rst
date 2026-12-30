Auxiliary streaming input/output (C++)
========================================

Essentia's Python bindings expose most algorithms through ``essentia.standard`` and
``essentia.streaming``. A small set of **auxiliary** streaming helpers is aimed at
C++ applications. They connect external buffers or in-memory data to a streaming
network. Several of them are **class templates** (``VectorInput``, ``VectorOutput``)
or are not wrapped for Python (the ``RingBuffer*`` algorithms).

See also the connectors overview in :doc:`streaming_architecture` (``VectorInput`` /
``VectorOutput`` auto-connectors, Pool, FileOutput, and others).

Python note
-------------

``essentia.streaming.VectorInput`` is available in Python and is documented in the
:doc:`algorithms reference <algorithms_reference>` as a normal streaming algorithm.
The templated C++ ``VectorInput<TokenType>`` supports the same role for arbitrary token
types when you build a network in C++. ``VectorOutput`` and all ``RingBuffer*``
algorithms are **C++ only**.


Inventory
---------

+---------------------------+----------------------------------+----------------------------------+
| Name                      | Role                             | Python                           |
+===========================+==================================+==================================+
| ``VectorInput``           | Push tokens from a               | Yes (``streaming.VectorInput``)  |
|                           | ``std::vector`` into a network   |                                  |
+---------------------------+----------------------------------+----------------------------------+
| ``VectorOutput``          | Collect tokens from a source     | No (template / helper)           |
|                           | into a ``std::vector``           |                                  |
+---------------------------+----------------------------------+----------------------------------+
| ``RingBufferInput``       | Feed ``Real`` audio from another | No                               |
|                           | thread via a ring buffer         |                                  |
+---------------------------+----------------------------------+----------------------------------+
| ``RingBufferOutput``      | Read processed ``Real`` audio    | No                               |
|                           | from another thread              |                                  |
+---------------------------+----------------------------------+----------------------------------+
| ``RingBufferVectorOutput``| Like ``RingBufferOutput`` for    | No                               |
|                           | variable-size vector frames      |                                  |
+---------------------------+----------------------------------+----------------------------------+

Per-algorithm reference pages are listed under **Auxiliary input/output** in
:doc:`algorithms_reference`.


VectorInput and VectorOutput
------------------------------

In C++, include ``essentia/streaming/algorithms/vectorinput.h`` and
``vectoroutput.h``. You can either instantiate ``VectorInput<T>`` /
``VectorOutput<T>`` and connect their sources and sinks, or use the helper overloads
that take a ``std::vector<T>`` directly (see :doc:`streaming_architecture`).

``VectorInput`` exposes a single output ``data`` (type ``T``). It walks the
underlying vector in ``process()`` until exhausted, then returns ``PASS``.

``VectorOutput`` exposes a single input ``data`` and appends acquired tokens to the
vector passed to its constructor (or set with ``setVector``). Helper functions
``connect(source, std::vector<T>&)`` allocate a ``VectorOutput`` internally.


RingBufferInput and RingBufferOutput
--------------------------------------

These algorithms bridge a **real-time producer or consumer thread** and an Essentia
streaming network. Audio is carried as ``Real`` samples in a lock-protected ring
buffer (see ``essentia/utils/ringbufferimpl.h``).

* **RingBufferInput** — output ``signal`` (``Real``). Another thread pushes blocks
  of samples with ``add(Real* inputData, int size)`` while the scheduler pulls data
  in ``process()``.

* **RingBufferOutput** — input ``signal`` (``Real``). The network fills the buffer;
  another thread drains it with ``get(Real* outputData, int max)``, which returns the
  number of samples copied.

Both take parameter ``bufferSize`` (default ``8192``): the ring buffer capacity in
samples.

Create them from C++ with ``streaming::AlgorithmFactory::create("RingBufferInput")``
and ``create("RingBufferOutput")``, configure, wire them into the network, and run
the scheduler (for example with ``runGenerator`` on the input side). See example
``src/examples/streaming_ringbuffertofile.cpp``.


RingBufferVectorOutput
----------------------

``RingBufferVectorOutput`` accepts streaming tokens of type ``vector<Real>`` (one
frame per token). Each frame written to the ring buffer is prefixed by its length (one
``Real`` value), followed by the frame samples. Read data from another thread with
``get(Real* outputData, int max)`` and parse frames accordingly.

Parameter ``bufferSize`` (default ``8192``) is the ring buffer size in ``Real``
elements, not in frames.


Thread safety
-------------

The ring buffers synchronize producer and consumer threads, but Essentia streaming
algorithms are **not** generally safe to reconfigure while the network runs. Avoid
calling ``configure()`` or rebuilding the network from the audio callback thread. See
`Using Essentia real-time <FAQ.html#using-essentia-real-time>`_ in the FAQ.
