import { Socket, Server } from 'socket.io';
import { logger } from '../config/logger.config.js';

export const registerDashboardHandlers = (io: Server, socket: Socket) => {
  socket.on('subscribe:dashboard', () => {
    socket.join('dashboard');
    logger.info(`Socket [${socket.id}] joined dashboard room`);
  });

  socket.on('unsubscribe:dashboard', () => {
    socket.leave('dashboard');
    logger.info(`Socket [${socket.id}] left dashboard room`);
  });
};
