# Measured costs

Moved here word for word from the README. "Status", which the last note names, is in [status.md](status.md); the paragraph it means is the one that begins "After the first commit".

On one server, the replica built 20 workloads generated with one seed. In each capture-off run, it built the workload without creating an evidence store. In each capture-on run, it also recorded evidence in a Waterwhite store. The store, metadata, query, proof walk and repair figures come from the capture-on runs; the two rows of query time and proof walk time are the exception described in the note under the tables. The machine: type `CPX62-shared-vCPU` (the name the caller gave the runner: a cloud server with 16 shared virtual CPUs), 32,853,516,288 bytes of memory (about 32.9 GB), Ubuntu 24.04.4 LTS, role "server". The tables give two of the 20 workloads, one of 10,000 and one of 100,000 source records. Both tables show 2,000 characters per source record, one derivation, four sources and a partitioned layout. This was the only combination measured at both 10,000 and 100,000 source records. The larger set had a higher measured build rate in each capture mode at each worker setting. The timings do not identify the reason. `docs/measurements.md` gives all 20 workloads. The peaks come from a second pass of the same runs with the sampler on. Throughput is the number of source records in the workload per second of elapsed `build-set` time. A throughput, a query time and a proof walk time is the median of three runs; a peak memory is the greatest of three; a byte figure is the number the runs wrote, or the lowest and highest of the three when they differ.

There is one table for each worker setting. In the timed and memory passes, the runner launched one-worker builds in groups of six and four-worker builds in groups of three. The worker count and the number of builds launched together both changed. No workload ran alone as a reference. The tables are not a comparison of the two settings.

One worker, builds launched in groups of six:

| figure | 10,000 records | 100,000 records |
|---|---|---|
| throughput, capture off (source records/s) | 315.6 | 1,562.6 |
| throughput, capture on (source records/s) | 192.4 | 446.6 |
| peak memory, capture off (MB) | 1,412.2 | 1,989.1 |
| peak memory, capture on (MB) | 1,422.8 | 2,017.1 |
| build folder, capture off (bytes) | 76,969,988 | 786,182,847 to 786,182,849 |
| build folder, capture on (bytes) | 77,686,377 | 793,354,718 to 793,354,728 |
| store file (bytes) | 11,870,208 | 125,243,392 |
| metadata per record (bytes) | 77.33 | 81.72 |
| metadata per parent link (bytes) | 27.57 | 30.90 |
| metadata per stored step trace (bytes) | 268.43 | 286.03 |
| query time (s), measured on a laptop on the tree `47a506ae`, median of 3 runs | 1.77 | 18.06 |
| proof walk time (s), measured on a laptop on the tree `47a506ae`, median of 3 runs | 2.21 | 21.37 |
| repair bytes counted as read (bytes) | 89,556,585 | 918,598,110 to 918,598,120 |
| repair bytes counted as rewritten (bytes) | 70,628,518 to 70,628,520 | 724,030,273 to 724,030,277 |

Four workers, builds launched in groups of three:

| figure | 10,000 records | 100,000 records |
|---|---|---|
| throughput, capture off (source records/s) | 804.8 | 2,748.4 |
| throughput, capture on (source records/s) | 297.7 | 522.4 |
| peak memory, capture off (MB) | 5,323.1 | 5,912.1 |
| peak memory, capture on (MB) | 5,342.3 | 5,934.5 |
| build folder, capture off (bytes) | 76,969,984 to 76,969,987 | 786,182,835 to 786,182,843 |
| build folder, capture on (bytes) | 77,686,374 to 77,686,377 | 793,354,717 to 793,354,728 |
| store file (bytes) | 11,870,208 | 125,243,392 |
| metadata per record (bytes) | 77.33 | 81.72 |
| metadata per parent link (bytes) | 27.57 | 30.90 |
| metadata per stored step trace (bytes) | 268.43 | 286.03 |
| query time (s), measured on a laptop on the tree `47a506ae`, median of 3 runs, on the store built with one worker | 1.77 | 18.06 |
| proof walk time (s), measured on a laptop on the tree `47a506ae`, median of 3 runs, on the store built with one worker | 2.21 | 21.37 |
| repair bytes counted as read (bytes) | 89,556,582 to 89,556,585 | 918,598,109 to 918,598,120 |
| repair bytes counted as rewritten (bytes) | 70,628,517 to 70,628,521 | 724,030,276 to 724,030,281 |

The build-folder total excludes the store file. Each metadata figure is divided over the stored rows of its kind; for 10,000 source records the store holds 29,398 record rows. The replica runs the repair on a copy of the store. It counts the historical build size and the starting store size as bytes read. It counts the repaired build size and the increase in store size as bytes rewritten.

Each figure holds for its workload on the machine that measured it (the server, except the two rows named in the note below) under the conditions listed in `docs/measurements.md`, and for nothing else: not for another machine, another corpus or another size.

The query time and proof walk time rows are not from the server. They were measured again after the statement of the store that finds the trace rows of one document was changed and the limit of the proof walk's table of verdicts was raised (see the paragraph at the top of Status): on one laptop (Fedora 44, 13 GB of memory, the four-core quota of its test slice), one run at a time, with one worker, on the tree `47a506ae` (the tree before the README was changed to show these figures), for the workload of these tables (2,000 characters, one derivation, four sources, partitioned), by the replica's own cell runner, as the median of three runs. Both tables show the same two rows. The stores built with one worker and with four workers were byte-identical at 10,000 records (four stores compared), and the store of 100,000 records built with one worker has the size of the first measurement's four-worker store (125,243,392 bytes); a four-worker store of 100,000 records was not built on the laptop. The ranges of the three runs are 1.77 to 1.80 s and 2.18 to 2.35 s at 10,000 records, and 17.53 to 18.19 s and 21.13 to 21.69 s at 100,000 records. On the same laptop and the same workload with the tree before the change (`f1bdaf4f`), the medians were 3.40 s and 3.72 s at 10,000 records and 230.96 s and 252.78 s at 100,000 records. The proof walk keeps a table of verdicts that it empties when it holds 1,000,000 entries (see "Memory" in `docs/coverage.md`). The walks of these two stores hold about 29,000 and 299,000 entries, so they do not empty it: a probe counted 299,488 entries and no emptying on the store of 100,000 records. On the tree `4ad1deb7`, where the limit was 200,000, the proof walk at 100,000 records took 42.26 s (median of 3) and emptied the table four times; in a probe on the same store with the limit raised in the process, one run of the walk took 21.5 s against 42.3 s for one run at the limit, with the same output. The other rows of the tables are the first measurement's figures from the server and were not measured again. Figures from different machines are not comparable.
