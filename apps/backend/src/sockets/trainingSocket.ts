import { Socket, Server } from 'socket.io';
import { logger } from '../config/logger.config.js';

export const registerTrainingHandlers = (io: Server, socket: Socket) => {
  socket.on('subscribe:job', (data: { jobId: string }) => {
    const { jobId } = data;
    if (jobId) {
      socket.join(`job:${jobId}`);
      logger.info(`Socket [${socket.id}] joined room: job:${jobId}`);
    }
  });

  socket.on('unsubscribe:job', (data: { jobId: string }) => {
    const { jobId } = data;
    if (jobId) {
      socket.leave(`job:${jobId}`);
      logger.info(`Socket [${socket.id}] left room: job:${jobId}`);
    }
  });
};
