# soma

soma is a continual learning architecture. its current runtime, somatic core, combines a fixed-capacity
multiscale count store, a finite copy ring, and a causal attention learner whose weights can keep updating as it reads.

this repository archives the runtime source, research notebook, paper and logOS language. the historical
somatic core mirror ends at 1.6.1. the live registry publishes current signed bundles, including their locked
source and release notes. [runtime releases](https://logossoma.com/api/runtimes)

| | |
|---|---|
| [`runtimes/`](runtimes) | historical runtime source, from v8 to somatic core 1.6.1. mirrored versions have tags |
| [`LINEAGE.md`](LINEAGE.md) | what each version tested, what survived, and where the evidence is |
| [`notebook/`](notebook) | the developments notebook, as published, with the evidence records |
| [`paper/`](paper) | time is all you need: the original manuscript |
| [`platform/`](platform) | the logOS language, the `logos` command line, and how programs and agents use it |
| [`tools/verify.py`](tools/verify.py) | check any release here against logOS's signed record |

## check it

each mirrored release is unpacked at its tag, with its logOS record beside the source.

```
python3 tools/verify.py somatic-core-1.6.1
python3 tools/verify.py --all
```

for each release: the hashes agree with logOS's record; the signature verifies (somatic core from 1.4.0); the bundle
logOS serves today unpacks to exactly the tag's files. nothing is taken on this repository's word.

## the current runtime

use the [current implementation guide](https://logossoma.com/api/specs.md) and the
[historical 1.6.1 specification](runtimes/somatic_core/SPEC.md) for their respective releases.

converted instruct models can work in a linked project folder. the current terminal supports
`/train --workspace . 3x` to generate and train on examples from the active agent environment.
[command reference](https://logossoma.com/api/help.md) ·
[conversion and search results](https://logossoma.com/developments/we-are-what-we-remember)

run it in [soma](https://logossoma.com/download) on mac or windows, or on a gpu rented through your own runpod account
from [logOS](https://logossoma.com).

## worth knowing

- results are in the notebook, each with its protocol, exposure and gaps. one seed is one seed.
- the code that produced each notebook result is being added under `research/`, pinned to the entries that cite it.
  until an entry names a revision here, its source is the release it used and its own methods section.
- research software, provided as it is, without warranty.

MIT · [logossoma.com](https://logossoma.com) · [llms.txt](https://logossoma.com/llms.txt)
