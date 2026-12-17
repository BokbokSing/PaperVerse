export const PERSISTENCE_SCHEMA_VERSION = 1;
export const SETTINGS_STORAGE_KEY = 'paperverse:v1:settings';

export function notesStorageKey(sessionId: string): string {
  return `paperverse:v1:notes:${sessionId}`;
}
