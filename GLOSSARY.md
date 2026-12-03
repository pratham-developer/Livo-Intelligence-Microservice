# Livo Intelligence Service

Analytical domain that transforms customer hotel **Reviews** into aggregated, topic-wise sentiment insights per **Hotel**.

## Language

**Hotel**:
A property listed on Livo whose **Reviews** are analyzed as an independent corpus.
_Avoid_: Property, listing, venue

**Review**:
An immutable customer rating and text comment submitted for a **Hotel** booking.
_Avoid_: Feedback, comment, post

**Snippet**:
A single-aspect clause or sentence extracted from a **Review** before topic discovery and sentiment classification.
_Avoid_: Chunk, segment, fragment

**Topic**:
A recurring theme discovered within a **Hotel**'s **Snippet** corpus for a specific **Generation**, carrying aggregate sentiment counts and a summary.
_Avoid_: Category, tag, cluster

**Hotel Analysis**:
The published set of **Topics** and aggregate statistics for a **Hotel** at a given **Generation**.
_Avoid_: Report, insight summary, profile

**Generation**:
A monotonically increasing version number identifying one complete **Hotel Analysis** run.
_Avoid_: Version, run ID, revision

**Watermark**:
A per-**Hotel** monotonic **Review** sequence number bounding the exact corpus included in a **Generation**.
_Avoid_: Cursor, checkpoint, timestamp cutoff

**Clustering State**:
The per-**Hotel** lifecycle state governing whether a **Hotel** is awaiting enough **Reviews**, idle, queued, actively processing, or failed.
_Avoid_: Job status, sync state
