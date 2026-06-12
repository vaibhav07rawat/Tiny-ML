import jwt from 'jsonwebtoken';
import { Request, Response, NextFunction } from 'express';
import { ApiError } from '../../shared/utils/ApiError.js';
import { config } from '../../config/app.config.js';

export interface AuthenticatedRequest extends Request {
  userId?: string;
}

export const verifyJWT = (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
  const authHeader = req.headers.authorization;
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    return next(new ApiError(401, 'Unauthorized: Access token missing.'));
  }

  const token = authHeader.split(' ')[1];
  try {
    const decoded = jwt.verify(token, config.JWT_SECRET) as { sub: string };
    req.userId = decoded.sub;
    next();
  } catch (error) {
    return next(new ApiError(401, 'Unauthorized: Access token expired or invalid.'));
  }
};
