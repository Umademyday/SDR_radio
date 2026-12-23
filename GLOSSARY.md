# SDR_radio

Receiving broadcast FM with an RTL-SDR dongle and turning raw I/Q samples into
audio. The language below is what the code is named after: in a receiver, the
same buffer means different things at different sample rates, so the words have
to be precise about which stage they belong to.

## Language

### The signal

**Capture**:
A recording of raw I/Q as the dongle produced it, interleaved unsigned 8-bit.
_Avoid_: recording, sample file, dump

**I/Q**:
Complex samples, the in-phase and quadrature pair that represents a radio signal
at baseband.
_Avoid_: data, samples (alone), signal (alone)

**Baseband**:
The stage at which the wanted station sits centred on 0 Hz, after the capture
rate has been decimated and neighbouring channels filtered away.
_Avoid_: IF, intermediate frequency

**Deviation**:
How far the carrier's instantaneous frequency has been pushed from centre, in Hz.
It *is* the audio waveform: broadcast FM swings out towards ±75 kHz at full
modulation.
_Avoid_: frequency offset, modulation depth

**Discriminator**:
The stage that recovers deviation from I/Q by differentiating the carrier's
phase.
_Avoid_: demodulator, detector

**Pilot**:
The 19 kHz tone a stereo transmitter adds above the mono band. It is the reason
the audio low-pass has to be steep: leaked, it is audible as a whistle.
_Avoid_: stereo tone, subcarrier (that is the 38 kHz one)

**De-emphasis**:
The treble roll-off a receiver applies to undo the transmitter's matching boost.
Europe uses a 50 µs time constant.
_Avoid_: equalisation, tone correction

**Station**:
A broadcast frequency, held as whole Hz. Never a float in megahertz once it has
left the command line.
_Avoid_: channel, frequency (alone)

**Tick**:
One position on the 100 kHz raster broadcast FM is allocated on, counted from
zero -- 882 is 88.2 MHz. The slider's unit, because integers cannot drift.
_Avoid_: step, notch, slider value

**Band**:
The 87.5-108.0 MHz range this receiver is built for. A Station outside it is
refused: the sample rate, deviation limit and de-emphasis all assume broadcast
FM. Not the width of what the dongle can see at once -- that is a Span.
_Avoid_: range, spectrum

**Centre**:
Where the tuner is parked, as whole Hz. Wider than a Station: a Centre may be
anywhere the tuner can reach, and nothing promises the receiver can demodulate
what is there. Every Station is a Centre; most Centres are not Stations.
_Avoid_: frequency, tuning, station (that is the narrower idea)

**Span**:
The stretch of spectrum the dongle sees in one go -- 1.8 MHz, the capture
sample rate -- sitting on the Centre. About nine raster positions either side
of the tuned Station. With no offset tuning the Span always straddles what is
playing, which is why moving the Span changes what you hear.
_Avoid_: band, window, bandwidth

**Bin**:
One frequency cell of a Span, 1,758 Hz wide. What a single column of the
Waterfall is a measurement of.
_Avoid_: bucket, channel, step

**Waterfall**:
The scrolling picture of a Span: one Block per row, power as colour, newest
along the bottom edge. It shows where transmitters are, not what any of them is
saying.
_Avoid_: spectrogram, heatmap, plot

**Block**:
One fixed-size batch of samples, the unit the live receiver works in. Its size is
a receiver constraint, not a hardware one: it has to keep every decimator in
phase from one block to the next.
_Avoid_: chunk, buffer, frame

### The seam between the radio and the outside world

**I/Q Source** (`IqSource`):
Where a block of raw capture bytes comes from. The dongle is one; a recorded or
synthetic capture is another, which is what lets the receiver run with no
hardware present.
_Avoid_: input, reader, device

**Tunable I/Q Source** (`TunableIqSource`):
An I/Q Source whose tuner can also be moved to another station mid-stream. Kept
separate from I/Q Source because a recorded capture genuinely cannot be retuned.
_Avoid_: radio, dongle (those are a specific one)

**Audio Sink** (`AudioSink`):
Where finished PCM audio goes. The speakers are one; in a test, something that
keeps the audio instead of playing it.
_Avoid_: output, player, writer

**Retune**:
Moving a Tunable I/Q Source to a new station mid-stream. Not just a tuner
command: samples already in flight belong to the old station and every filter's
state describes it, so both have to go too.
_Avoid_: tune (that is the initial one), change station
