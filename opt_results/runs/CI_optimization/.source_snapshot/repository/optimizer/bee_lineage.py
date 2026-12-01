"""Reconstruct persistent Bees search histories from recorded IDs and restart parents."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SiteLineageHistory:
    """Plot-only history; every initial site owns one persistent display lineage.

    roots: Initial site IDs, in stable display order.
    members: root -> chronological site IDs, including retired/restarted sites.
    root_for_site: Each member's root ID.
    current_site: root -> most recently retained site in that display lineage.
    events: Replacement records with epoch/p/version, old/new IDs and CI values.
        kind='restart' uses an actual recorded parent relationship.
        kind='scout_replacement' fills a vacated display slot. A global scout is
        independently sampled; this display relationship is NOT search ancestry.
    """

    roots: list[int]
    members: dict[int, list[int]]
    root_for_site: dict[int, int]
    current_site: dict[int, int]
    events: list[dict]


def trace_site_lineages(records, initial_site_ids):
    """Return complete lineages without modifying input records or evaluating CI.

    Input must start with the recorded initial/refresh state and be ordered by
    epoch, objective version, and event. CI rank changes never move a surviving
    site into another lineage. Restarts inherit their recorded parent's lineage.
    Incoming global scouts fill vacant lineages in ascending root/new-site ID
    order; the log explicitly calls this a display-slot relationship.

    A restart candidate can be discarded in the SAME update. Both its restart
    and the subsequent scout replacement remain logged in the original lineage.
    Initial/rescore events preserve identities and never create restart events.
    """
    roots = sorted(initial_site_ids)
    members = {root: [root] for root in roots}
    root_for_site = {root: root for root in roots}
    active = {root: root for root in roots}
    scores = {}
    events = []

    def replace_site(row, root, new_site, new_ci, kind):
        """Append one transition; retain the earlier member and its history."""
        old_site = active[root]
        events.append(dict(epoch=row['epoch'], objective_version=row['objective_version'], p=row['p'],
                           lineage_id=root, old_site_id=old_site, new_site_id=new_site,
                           old_ci=scores[old_site], new_ci=new_ci, kind=kind,
                           relationship='restart_parent' if kind == 'restart' else 'display_slot',
                           retained=new_site in row['site_ids'].tolist()))
        members[root].append(new_site)
        root_for_site[new_site] = root
        active[root] = new_site
        scores[new_site] = new_ci

    for row in records:
        current = dict(zip(row['site_ids'].tolist(), row['site_objectives'].tolist()))
        if row['event'] == 'update':
            # A local winner can be displaced by a scout in the same update.
            # Recover its final local CI even when it is absent from retained sites.
            for old_site in active.values():
                values = row['candidate_objectives'][row['candidate_site_ids'] == old_site]
                if values.numel():
                    scores[old_site] = max(scores[old_site], float(values.max()))
            for link in row['restart_links']:
                parent = link['old_site_id']
                root = root_for_site.get(parent)
                if root is None or active[root] != parent:
                    raise ValueError(f'Restart parent {parent} is not an active recorded site.')
                replace_site(row, root, link['new_site_id'], link['new_ci'], 'restart')

            vacant = [root for root in roots if active[root] not in current]
            incoming = sorted(set(current) - set(active.values()))
            if len(vacant) != len(incoming):
                raise ValueError('Recorded site replacements do not preserve the initial site count.')
            for root, new_site in zip(vacant, incoming):
                replace_site(row, root, new_site, current[new_site], 'scout_replacement')
        if set(current) != set(active.values()):
            raise ValueError('Recorded initial/refresh sites do not match the lineage state.')
        scores = current

    return SiteLineageHistory(roots, members, root_for_site, active, events)
