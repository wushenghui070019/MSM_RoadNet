import os

import numpy as np
import torch
from nets.unet_training import CE_Loss, Dice_loss, Focal_Loss, Total_Loss
from tqdm import tqdm

from utils.utils import get_lr
from utils.utils_metrics import f_score, generate_classification_report
from sklearn.metrics import classification_report
import torch.nn.functional as F


def fit_one_epoch(model_train, model, loss_history, eval_callback, optimizer, epoch, epoch_step, epoch_step_val, gen, gen_val, Epoch, cuda, dice_loss, focal_loss, edge_loss, cls_weights, num_classes, fp16, scaler, save_period, save_dir, local_rank=0):
    total_loss      = 0
    total_f_score   = 0

    val_loss        = 0
    val_f_score     = 0

    if local_rank == 0:
        print('Start Train')
        pbar = tqdm(total=epoch_step,desc=f'Epoch {epoch + 1}/{Epoch}',postfix=dict,mininterval=0.3)
    model_train.train()
    for iteration, batch in enumerate(gen):
        if iteration >= epoch_step: 
            break
        imgs, pngs, labels = batch
        # print("imgs has nan?", torch.isnan(imgs).any())
        # print("labels has nan?", torch.isnan(labels).any())
        with torch.no_grad():
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs    = imgs.cuda(local_rank)
                pngs    = pngs.cuda(local_rank)
                labels  = labels.cuda(local_rank)
                weights = weights.cuda(local_rank)

        optimizer.zero_grad()
        if not fp16:
            #----------------------#
            #   Forward pass
            #----------------------#
            outputs = model_train(imgs)
            #----------------------#
            #   Loss calculation
            #----------------------#
            if focal_loss:
                loss = Focal_Loss(outputs, pngs, weights, num_classes = num_classes)
            else:
                loss = CE_Loss(outputs, pngs, weights, num_classes = num_classes)

            if dice_loss:
                main_dice = Dice_loss(outputs, labels, weights)
                loss      = loss + main_dice

            with torch.no_grad():
                #-------------------------------#
                #   Calculate f_score
                #-------------------------------#
                _f_score = f_score(outputs, labels)

            loss.backward()

            # Add gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
        else:
            from torch.cuda.amp import autocast
            with autocast():
                #----------------------#
                #   Forward pass
                #----------------------#
                outputs = model_train(imgs)
                #----------------------#
                #   Loss calculation
                #----------------------#
                if focal_loss:
                    loss = Focal_Loss(outputs, pngs, weights, num_classes=num_classes)
                else:
                    loss = CE_Loss(outputs, pngs, weights, num_classes=num_classes)

                if dice_loss and edge_loss:
                    loss = Total_Loss(outputs, labels)

                if dice_loss:
                    main_dice = Dice_loss(outputs, labels, weights)
                    loss = loss + main_dice

                with torch.no_grad():
                    #-------------------------------#
                    #   Calculate f_score
                    #-------------------------------#
                    _f_score = f_score(outputs, labels)

            #----------------------#
            #   Backward pass
            #----------------------#
            scaler.scale(loss).backward()

            # Add gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()

        total_loss      += loss.item()
        total_f_score   += _f_score.item()
        
        if local_rank == 0:
            pbar.set_postfix(**{'total_loss': total_loss / (iteration + 1), 
                                'f_score'   : total_f_score / (iteration + 1),
                                'lr'        : get_lr(optimizer)})
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Train')
        print('Start Validation')
        pbar = tqdm(total=epoch_step_val, desc=f'Epoch {epoch + 1}/{Epoch}',postfix=dict,mininterval=0.3)

    model_train.eval()
    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break
        imgs, pngs, labels = batch
        with (torch.no_grad()):
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs    = imgs.cuda(local_rank)
                pngs    = pngs.cuda(local_rank)
                labels  = labels.cuda(local_rank)
                weights = weights.cuda(local_rank)
            # print(imgs.shape, pngs.shape, labels.shape)
            #----------------------#
            #   Forward pass
            #----------------------#
            outputs = model_train(imgs)
            # print(outputs.shape)
            #----------------------#
            #   Loss calculation
            #----------------------#
            if focal_loss:
                loss = Focal_Loss(outputs, pngs, weights, num_classes=num_classes)
            else:
                loss = CE_Loss(outputs, pngs, weights, num_classes=num_classes)

            if dice_loss and edge_loss:
                loss = Total_Loss(outputs, labels)

            if dice_loss:
                main_dice = Dice_loss(outputs, labels, weights)
                loss = loss + main_dice
            #-------------------------------#
            #   Calculate f_score
            #-------------------------------#
            _f_score    = f_score(outputs, labels)

            val_loss    += loss.item()
            val_f_score += _f_score.item()
            
        if local_rank == 0:
            pbar.set_postfix(**{'val_loss'  : val_loss / (iteration + 1),
                                'f_score'   : val_f_score / (iteration + 1),
                                'lr'        : get_lr(optimizer)})
            pbar.update(1)
            
    if local_rank == 0:
        pbar.close()
        print('Finish Validation')
        loss_history.append_loss(epoch + 1, total_loss/ epoch_step, val_loss/ epoch_step_val)
        eval_callback.on_epoch_end(epoch + 1, model_train)
        print('Epoch:'+ str(epoch+1) + '/' + str(Epoch))
        print('Total Loss: %.3f || Val Loss: %.3f ' % (total_loss / epoch_step, val_loss / epoch_step_val))

        # -----------------------------------------------#
        #   Create checkpoint directory
        # -----------------------------------------------#
        checkpoint_dir = os.path.join(save_dir, 'checkpoint')
        os.makedirs(checkpoint_dir, exist_ok=True)

        # -----------------------------------------------#
        #   Save model periodically
        # -----------------------------------------------#
        # if (epoch + 1) % save_period == 0 or epoch + 1 == Epoch:
        #     torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'ep%03d-loss%.3f-val_loss%.3f.pth' % (
        #         (epoch + 1), total_loss / epoch_step, val_loss / epoch_step_val)))
        # Save the last epoch model
        if epoch + 1 == Epoch:
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'ep%03d-loss%.3f-val_loss%.3f.pth' % (
                (epoch + 1), total_loss / epoch_step, val_loss / epoch_step_val)))


        # -----------------------------------------------#
        #   Save best model
        # -----------------------------------------------#
        if len(loss_history.val_loss) <= 1 or (val_loss / epoch_step_val) <= min(loss_history.val_loss):
            print('Save best model to checkpoint/best_epoch_weights.pth')
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, "best_epoch_weights.pth"))

        # -----------------------------------------------#
        #   Save last epoch model
        # -----------------------------------------------#
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, "last_epoch_weights.pth"))
