# System architecture

```mermaid
flowchart LR
    U[UCI minute measurements] --> Q[Hourly quality filter]
    Q --> T[2007–2008 training]
    Q --> V[2009 validation]
    Q --> X[2010 held-out testing]
    T --> A[Q-learning and Double DQN]
    E[Battery physics and tariff simulator] <--> A
    V --> C[Checkpoint and configuration selection]
    A --> C
    C --> F[Frozen policies]
    X --> B[Common evaluation harness]
    F --> B
    R[Idle and causal tariff rule] --> B
    O[Noncausal optimization bound] --> B
    E --> B
    B --> S[Metrics, trajectories and uncertainty]
    S --> D[Dashboard, figures, report and presentation]
```

The real data supply only historical demand. Simulated price, battery state,
actions and rewards are separate. Neither the oracle solution nor future demand
is used as an RL training signal. Evaluation shares physical rules and terminal
accounting across controllers.

The simulator has no network dependency. The dashboard reads committed evidence
for its benchmark view and runs only the causal rule for changed battery sizing.
This prevents presenting out-of-distribution pretrained RL behavior as a validated
scenario result.

The environment is a finite 24-hour Gymnasium problem. The terminal flag represents
the true end of that defined task, so learning targets do not bootstrap there.
It is not an arbitrary truncation of a continuous dispatch task.

Models and processed demand are local files. No account, credential, remote model
endpoint, or private API is required to run the project. Raw UCI download is the
only optional application-level network operation.
