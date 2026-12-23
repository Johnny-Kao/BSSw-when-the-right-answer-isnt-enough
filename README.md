# When the Right Answer Isn't Enough

**Johnny Kao**

*Draft for editorial review. Not published or accepted by BSSw.*

![Conceptual illustration of two initially identical computational paths diverging.](hero.png)

Two bugs in widely used scientific software show why checking the answer is not always enough.

**If a computer gives you the right answer, does that mean the calculation went right?**

Imagine asking a computer to find a number whose cube equals 1.
You tell it to search between 1 and 10.
One end of that interval is already the answer: 1 × 1 × 1 = 1.
Once the software checks that boundary, there is no need to keep searching.

Now imagine that it returns the correct answer, but reports that it took more than five million search steps to find it.

This is not a made-up puzzle.
It happened in a follow-up experiment involving software used for scientific calculations.
Another experiment produced an equally surprising result: two repeatable random number streams stopped matching after an operation that the software had rejected.

I contributed fixes to the original bugs in SciPy and NumPy, two widely used Python libraries for scientific computing.
The experiments that followed raised a more general question: what else should we check when a calculation appears to succeed?

## Two bugs, one surprisingly simple cause

Both problems had been reported by members of the NumPy and SciPy communities.
Looking at their reports and the underlying code revealed something interesting: neither bug was in the mathematics.
Both came down to doing things in the wrong order.

### The answer was right. The count was not.

Finding the number that makes an equation equal zero is called *root finding*.
In our opening example, the software needs to find the value of `x` for which `x**3 - 1` is zero.
It can check the ends of the interval before starting an iterative search.

Scientific software often reports how much work it did as well as the answer it found.
Four SciPy solvers could return the correct answer at an endpoint before setting the number of search steps to zero.
The result was right, but the uninitialized count could contain an arbitrary value.
Checking the answer alone would never reveal the problem.

### The error was right. The next numbers were not.

Imagine two decks of cards shuffled into exactly the same order.
If you draw the same number of cards from each, the next cards should still match.
Computer-generated random numbers work in a similar way: the same starting setting, or *seed*, can produce the same sequence.
That is useful when researchers need to repeat an experiment.

In NumPy, two generators started with the same seed and produced 17 identical numbers.
I then examined what happens when an invalid request is made to reinitialize one of the generators.
The expected error occurred.
Both high-level generators kept working, and the next three values still matched.
The fourth did not.

The generator used in this experiment, Philox, prepares random values in blocks.
The affected code could change its internal key before rejecting an invalid counter, while unused values from the old block were still waiting to be returned.
The two sequences only diverged when a fresh block was needed.
The original report also showed that some lower-level operations could crash after failed reinitialization.
Explicitly calling the initializer is unusual; it was used here to isolate the defect, not as a recommended way to reseed NumPy.

![Two execution paths: an early return leaves the iteration count uninitialized; a rejected reinitialization changes generator state.](mechanism.png)

Figure 1. Two simplified execution paths: SciPy skipped a necessary step when returning early; NumPy changed state before it knew the request was valid.

## Why this matters beyond one library

Scientific software is often assembled from several libraries.
An error in one component can reach another without causing the overall calculation to fail.

Consider Statsmodels, a library used for statistical modeling.
It relies on SciPy for some equation-solving tasks.
A controlled call to its root-finding helper returned the correct answer and the correct number of function evaluations, but recorded 5,570,348 iterations.
That is one observed value; uninitialized counts can vary between runs.

Another experiment used Statsmodels to calculate sample sizes for a statistical study.
The targets were deliberately chosen so that the known answers fell at the ends of the solver's search interval.
The sample sizes, 2 and 50, were recovered correctly, but both calculations reported one iteration instead of zero.
That is perhaps more interesting than the millions: a plausible but incorrect value is much harder to spot.
It could mislead someone comparing solver effort, even though the estimated sample size is right.

For the random number experiment, the next question was whether the change could be observed in a real statistical function.
Both generators were passed to SciPy's bootstrap routine in a separate experiment.
Bootstrapping repeatedly resamples observed data to estimate uncertainty.
Here, both runs used the same ten synthetic observations and 999 resamples, with identical initial settings and 17 initial draws.

![Two Philox streams diverge on the fourth draw; two bootstrap confidence intervals differ.](experiment.png)

Figure 2. (A) The two random streams match for three draws, then diverge.
(B) In a separate controlled experiment with the same initial setup, the estimated confidence intervals differ.

Both runs completed normally, but their estimated 95% confidence intervals differed.
Neither interval is necessarily statistically wrong.
The issue is that a rejected operation changed the random stream and therefore changed a calculation that was intended to be repeatable.
These are controlled examples of possible downstream effects, not evidence that a published research finding was affected.

## Fixing the code and improving the tests

The code changes were small.
In SciPy, initialize the iteration counter before any successful early return.
In NumPy, validate the input before changing the existing generator state.
Neither fix required changing the mathematical algorithm.

For developers working on other scientific software, the more useful lesson is how to design a test that would catch each defect.

### Ask a second question about a known answer

An equation whose root lies exactly at an endpoint gives us two things we can verify: the answer and the expected number of search steps.
The test is only a few lines long:

```python
from scipy.optimize import root_scalar

result = root_scalar(lambda x: x**3 - 1,
                     bracket=(1, 10), method="brentq")
assert result.root == 1
assert result.converged
assert result.iterations == 0  # Exact boundary-case oracle
```

A test that stops after checking the root and convergence misses the defect.
The extra assertion makes the diagnostic information part of the test.
Testing both endpoints and other solver implementations gives this check broader coverage.

### Keep an unchanged object as a control

For a stateful component, start with two equivalent objects.
Apply an operation that should be rejected without changing the state of one, then compare what both objects do afterward.
There is no need to hard-code the random values that should be generated.

```python
import numpy as np

bitgen = np.random.Philox(1234)
test = np.random.Generator(bitgen)
control = np.random.Generator(np.random.Philox(1234))
np.testing.assert_array_equal(test.random(17), control.random(17))
try:
    bitgen.__init__(seed=5678, counter="invalid")
except ValueError:
    pass
else:
    raise AssertionError("Expected ValueError")
np.testing.assert_array_equal(test.random(10), control.random(10))
```

On affected versions, run this example in a separate process, because certain calls after failed reinitialization can crash Python.
The comparison deliberately spans more than one output block: in this case, checking only the next number would miss the change.

Not every failed operation promises to preserve all existing state.
Check the actual behavior the interface is supposed to guarantee before deciding what to assert.

## What changed, and what to test next

Both fixes and their upstream regression tests have been merged.
The follow-up experiments reproduced the original symptoms and showed how they could appear in software built on top of these libraries.
The full downstream experiments have not yet been independently rerun against the exact patched builds.

Here are three inexpensive checks to consider when reviewing a scientific codebase:

- **Early returns:** Are all returned fields initialized, including diagnostic information, even when no iterative work is needed?
- **Rejected operations:** If an operation is supposed to leave an existing object unchanged, can a control object verify that promise?
- **Buffered or deferred work:** Does the test observe enough subsequent output to expose changes hidden by a cache or buffer?

None of these checks requires a new testing framework.
They are small additions to ordinary regression tests and code reviews, particularly useful for numerical solvers, simulation components, and other stateful scientific software.

The next time a calculation finishes immediately, or a software operation raises an error exactly as expected, it is worth asking one more question: did everything that was supposed to stay unchanged actually stay unchanged?

### Reproduction and further reading

The controlled experiments used Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, and Statsmodels 0.14.6 on Linux x86-64.
All input data were synthetic.
Figure 2 uses measurements from the repeated experiments.
Exact patched-build downstream results remain unverified.

For readers interested in the original implementation changes: [SciPy solver fix](https://github.com/scipy/scipy/pull/26225) and [NumPy generator fix](https://github.com/numpy/numpy/pull/32787).

**Acknowledgments.**
Thanks to the original bug reporters and the NumPy and SciPy maintainers and reviewers.

**AI disclosure.**
AI-assisted tools were used in the original contributions, as disclosed in the upstream pull requests, and in preparing the experimental scripts, analysis, and article draft.

### About the author

[**Johnny Kao**](https://github.com/Johnny-Kao) contributes to open-source scientific and numerical software, with an interest in software correctness, reliability, and reproducibility.
His contributions include fixes and regression tests for NumPy, SciPy, and other open-source projects.
He is particularly interested in the connections between low-level implementation guarantees and the behavior of software that depends on those guarantees.
