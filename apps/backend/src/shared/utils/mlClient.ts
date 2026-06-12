import { config } from '../../config/app.config.js';

export class MLClient {
  private static baseUrl = config.ML_SERVICE_URL;

  static async post(path: string, body: any): Promise<any> {
    const response = await fetch(`${this.baseUrl}${path}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      const errText = await response.text();
      throw new Error(`ML Service Error [${response.status}]: ${errText}`);
    }

    return response.json();
  }

  static async get(path: string): Promise<any> {
    const response = await fetch(`${this.baseUrl}${path}`);
    
    if (!response.ok) {
      const errText = await response.text();
      throw new Error(`ML Service Error [${response.status}]: ${errText}`);
    }

    return response.json();
  }
}
