import { Proposal } from '../../core/models';

export function advanceProposalRevision(proposal: Proposal): Proposal {
  if (proposal.revisions.length === 0) {
    return proposal;
  }
  return {
    ...proposal,
    activeRevisionIndex: (proposal.activeRevisionIndex + 1) % proposal.revisions.length,
  };
}
