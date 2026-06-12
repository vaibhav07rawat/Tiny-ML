import { Request, Response, NextFunction } from 'express';
import { ApiError } from '../utils/ApiError.js';
import { logger } from '../../config/logger.config.js';

export const errorHandler = (
  err: any,
  req: Request,
  res: Response,
  next: NextFunction
) => {
  let { statusCode, message } = err;

  if (!(err instanceof ApiError)) {
    statusCode = 500;
    message = 'Internal Server Error';
  }

  // Log all errors
  logger.error(err);

  res.status(statusCode).json({
    success: false,
    statusCode,
    message,
    errors: err.errors || [],
    timestamp: new Date().toISOString(),
  });
};
