export type AppLanguage = 'zh-CN' | 'en-US';
export type AppTheme = 'light' | 'dark';

export interface LocalSettings {
  readonly language: AppLanguage;
  readonly theme: AppTheme;
  readonly emailNotifications: boolean;
  readonly systemNotifications: boolean;
}

export const DEFAULT_LOCAL_SETTINGS: LocalSettings = {
  language: 'zh-CN',
  theme: 'light',
  emailNotifications: true,
  systemNotifications: true,
};
