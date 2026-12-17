import { ApplicationConfig, provideBrowserGlobalErrorListeners } from '@angular/core';

import { provideProductBffAdapters } from './core/adapters/product-bff/product-bff-adapter.providers';

export const appConfig: ApplicationConfig = {
  providers: [provideBrowserGlobalErrorListeners(), provideProductBffAdapters()],
};
