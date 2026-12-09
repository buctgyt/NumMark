# Basic watermark demonstration

In a prepared experiment workspace, run `./run.sh watermarks` or use `./run.sh watermarks --dataset HTRU2 --method QIM` for a single combination. Weekly and daily SST use the command-line names `Weekly_SST` and `Daily_SST`.

| Data | Selection | Methods per dataset |
|---|---|---:|
| HTRU2 and Dry Bean | First 512 test records. Shehab uses the first 2,048 to support its 128 partitions. | 25 |
| Electricity and Tourism | First 16 series with at least 96 consecutive eligible observations. Each contributes its first eligible window of length 96. | 21 |
| Weekly and daily SST | 16 sensor locations or northeast Pacific grid cells with 96 consecutive weekly or daily observations each. | 21 |

The demo uses 23 modifying methods at α = 0.01 and three zero-watermark methods. A modifying method embeds a message. A zero-watermark method registers the message and leaves the values unchanged. In both cases the receiver reads the saved carrier, and a separate scorer compares the recovered bits with the original message. The matrix shows errors divided by payload length. Unsupported combinations are marked separately. The paper uses full experiment conditions for its comparisons.
