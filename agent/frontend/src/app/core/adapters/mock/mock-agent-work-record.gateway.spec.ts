import { MockAgentWorkRecordGateway } from './mock-agent-work-record.gateway';

describe('MockAgentWorkRecordGateway', () => {
  const gateway = new MockAgentWorkRecordGateway();

  it('returns a separately fetched work record for a session and Agent pair', async () => {
    const record = await gateway.getRecord('session-apple-active', 'agent-structure');

    expect(record).toMatchObject({
      sessionId: 'session-apple-active',
      agentId: 'agent-structure',
    });
    expect(record?.entries[0]).toMatchObject({
      stage: 'structure',
      status: 'running',
    });
  });

  it('returns independent values and null for an unknown pair', async () => {
    const first = await gateway.getRecord('session-apple-active', 'agent-intent');
    const second = await gateway.getRecord('session-apple-active', 'agent-intent');

    expect(first).toEqual(second);
    expect(first).not.toBe(second);
    expect(await gateway.getRecord('missing-session', 'missing-agent')).toBeNull();
  });
});
