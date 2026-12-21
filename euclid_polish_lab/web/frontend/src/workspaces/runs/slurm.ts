/* Whether the shared SLURM feed has answered once: the feed itself reports an
 * empty list while its first poll is in flight. */
import { JOBS_FEED_KEY } from "../../api/jobs";
import { queryClient } from "../../api/query";

export function useSlurmAnswered(): boolean {
  return queryClient.getQueryState([...JOBS_FEED_KEY, "slurm"])?.data !== undefined;
}
