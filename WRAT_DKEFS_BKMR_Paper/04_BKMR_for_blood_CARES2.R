
# The code in this script conducts the Bayesian Kernel Machine Regression (BKMR)
# analyses for all outcomes from the CARES2 adolescent data.
# Due to the multitude of outcome variables, headings for each major section and
# outcome are delineated as follows:
#
###################################
## NEW SECTION/OUTCOME HEADING ####
###################################
#
# Additionally, there are subsection headings to indicate model convergence
# evaluation, plotting, and assessment of separate model outputs including
# individual metal effects, bivariate effects, and total mixture effects.
#
#
#
#################################
## Loading Packages and Data ####
#################################

library(stats)  
library(epiDisplay)
library(Hmisc)
library(nlme)
library(mgcv)
library(lme4)
library(psych)
library(plyr)
library(reshape2)
library(dplyr)
library(tidyverse)
library(tidystats)
library(broom)
library(ICC)
library(bkmr)
library(ggplot2)
library(arm)
library(coda)
library(bkmr)
library(bkmrhat)
library(EDISON)



#######################################
## Import Imputed Analytic Dataset ####
#######################################

data_with_cov = rio::import("generated_data/cares1_data_with_cov.csv")


cares$blood_mn_result<- as.numeric(cares$blood_mn_result)
cares$birth_weight_oz<- as.numeric(cares$birth_weight_oz)
cares <- cares %>%
  mutate(oz_to_lb = birth_weight_oz/16,
         bw = birth_weight_lb + oz_to_lb)





cares$community <- ifelse(grepl("-M", cares$record_id), 2,
                          ifelse(grepl("-C", cares$record_id), 1,
                                 ifelse(grepl("-P", cares$record_id), 2,
                                        ifelse(grepl("-EL", cares$record_id), 3, NA))))



##Replace negative values with LOD/sqrt(2)####
cares$blood_pb_result[cares$blood_pb_result < 0.34] <- 0.24
cares$blood_hg_result[cares$blood_hg_result < 0.24] <- 0.1697
cares$whole_blood_cd[cares$whole_blood_cd < 0.19] <- 0.13435
cares$hair_result_mn[cares$hair_result_mn < 2] <- 1.4142
cares$hair_result_pb[cares$hair_result_pb < 2] <- 1.4142
cares$hair_result_as[cares$hair_result_as < 2] <- 1.4142
cares$hair_result_cd[cares$hair_result_cd < 2] <- 1.4142
cares$bio_nail_as[cares$bio_nail_as < 0.0002] <- 0.00014
cares$bio_nail_cd[cares$bio_nail_cd < 0.0003] <- 0.000212
cares$cotinine[cares$cotinine < 0.05] <- 0.035355
cares$bm_hg1[cares$bm_hg1 < 0.038] <- 0.02687
cares$bm_cd1[cares$bm_cd1 < 0.025] <- 0.0176776
cares$tn_pb_ug_g[cares$tn_pb_ug_g < 0.0016] <- 0.00113
cares$tn_cr_ug_g[cares$tn_cr_ug_g < 0.0003] <- 0.000212
cares$tn_cd_ug_g[cares$tn_cd_ug_g < 0.0003] <- 0.000212
cares$sc_result[cares$sc_result < 0.05] <- 0.035355





####################################
## BKMR D-KEFS metal mix CARES2 ####
####################################


#Log-transform (adding a small constant to avoid log(0))
data_with_cov$log_blood_mn_result <- log(data_with_cov$blood_mn_result + 0.01)


data_with_cov$log_blood_pb_result <- log(data_with_cov$blood_pb_result + 0.01)


data_with_cov$log_whole_blood_cd <- log(data_with_cov$whole_blood_cd + 0.01)

data_with_cov$log_blood_hg_result <- log(data_with_cov$blood_hg_result + 0.01)






##############################
## BKMR For CARES 2 Blood ####
##############################


#Log-transform (adding a small constant to avoid log(0))
data_with_cov$log_bm_mn1 <- log(data_with_cov$bm_mn1 + 0.01)


data_with_cov$log_bm_pb1 <- log(data_with_cov$bm_pb1 + 0.01)


data_with_cov$log_bm_cd1 <- log(data_with_cov$bm_cd1 + 0.01)

data_with_cov$log_bm_hg1 <- log(data_with_cov$bm_hg1 + 0.01)


# Specifying Metal names for plots
metal_names = c("log_blood_hg_result" = "Hg",
                "log_blood_mn_result" = "Mn",
                "log_blood_pb_result" = "Pb",
                "log_whole_blood_cd" = "Cd",
                "log_bm_mn1" = "Mn",
                "log_bm_pb1" = "Pb",
                "log_bm_cd1" = "Cd",
                "log_bm_hg1" = "Hg")



###########################################################
## Assessing Geometric Mean & SD for imputed Variables ####
###########################################################


## CARES1

# Lead
exp(mean(data_with_cov$log_blood_pb_result))
exp(sd(data_with_cov$log_blood_pb_result))

# Mercury
exp(mean(data_with_cov$log_blood_hg_result))
exp(sd(data_with_cov$log_blood_hg_result))

# Cadmium
exp(mean(data_with_cov$log_blood_cd_result))
exp(sd(data_with_cov$log_blood_cd_result))

# Manganese
exp(mean(data_with_cov$log_blood_mn_result))
exp(sd(data_with_cov$log_blood_mn_result))


## CARES2

# Lead
exp(mean(data_with_cov$log_bm_pb1))
exp(sd(data_with_cov$log_bm_pb1))

# Mercury
exp(mean(data_with_cov$log_bm_hg1))
exp(sd(data_with_cov$log_bm_hg1))

# Cadmium
exp(mean(data_with_cov$log_bm_cd1))
exp(sd(data_with_cov$log_bm_cd1))

# Manganese
exp(mean(data_with_cov$log_bm_mn1))
exp(sd(data_with_cov$log_bm_mn1))





###############################
## CARES2 blood tm_cnlcomp ####
###############################

# Outcome
y <- data_with_cov$tm_cnlcomp

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_tmcnlcomp_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                       varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_tmcnlcomp_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_tmcnlcomp_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_tmcnlcomp_cares2blood <- ExtractPIPs(fitkm_tmcnlcomp_cares2blood)
write.csv(pip_tmcnlcomp_cares2blood, "fitkm_tmcnlcomp_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_tmcnlcomp_cares2blood, par="beta")
TracePlot(fit=fitkm_tmcnlcomp_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_tmcnlcomp_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_tmcnlcomp_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_tmcnlcomp_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_tmcnlcomp_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_tmcnlcomp_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_tmcnlcomp_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1

#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_tmcnlcomp_cares2blood.csv")





#####################################
## CARES2 blood and vf_lftcscale ####
#####################################

# Outcome
y <- data_with_cov$vf_lftcscale

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_vf_lftcscale_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                          varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_vf_lftcscale_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_vf_lftcscale_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_vf_lftcscale_cares2blood <- ExtractPIPs(fitkm_vf_lftcscale_cares2blood)
write.csv(pip_vf_lftcscale_cares2blood, "fitkm_vf_lftcscale_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_vf_lftcscale_cares2blood, par="beta")
TracePlot(fit=fitkm_vf_lftcscale_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_vf_lftcscale_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_vf_lftcscale_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_vf_lftcscale_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_vf_lftcscale_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_vf_lftcscale_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_vf_lftcscale_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1

#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_vflftcscale_cares2blood.csv")




#####################################
## CARES2 blood and vf_cftcscale ####
#####################################
 
# Outcome
y <- data_with_cov$vf_cftscale

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_vf_cftcscale_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                          varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_vf_cftcscale_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_vf_cftcscale_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_vf_cftcscale_cares2blood <- ExtractPIPs(fitkm_vf_cftcscale_cares2blood)
write.csv(pip_vf_cftcscale_cares2blood, "fitkm_vf_cftcscale_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_vf_cftcscale_cares2blood, par="beta")
TracePlot(fit=fitkm_vf_cftcscale_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_vf_cftcscale_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_vf_cftcscale_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_vf_cftcscale_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_vf_cftcscale_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_vf_cftcscale_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_vf_cftcscale_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_cftscale_cares2blood.csv")




#####################################
## CARES2 blood and df_combocomp ####
#####################################

# Outcome
y <- data_with_cov$df_combocomp

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_df_combocomp_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                          varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_df_combocomp_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_df_combocomp_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_df_combocomp_cares2blood <- ExtractPIPs(fitkm_df_combocomp_cares2blood)
write.csv(pip_df_combocomp_cares2blood, "fitkm_df_combocomp_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_df_combocomp_cares2blood, par="beta")
TracePlot(fit=fitkm_df_combocomp_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_df_combocomp_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_df_combocomp_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_df_combocomp_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_df_combocomp_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_df_combocomp_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_df_combocomp_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_dfcombocomp_cares2blood.csv")






###################################
## CARES2 blood and cw_cnrcomp ####
###################################

# Outcome
y <- data_with_cov$cw_cnrcomp

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_cw_cnrcomp_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                        varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_cw_cnrcomp_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_cw_cnrcomp_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_cw_cnrcomp_cares2blood <- ExtractPIPs(fitkm_cw_cnrcomp_cares2blood)
write.csv(pip_cw_cnrcomp_cares2blood, "fitkm_cw_cnrcomp_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_cw_cnrcomp_cares2blood, par="beta")
TracePlot(fit=fitkm_cw_cnrcomp_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_cw_cnrcomp_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_cw_cnrcomp_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_cw_cnrcomp_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_cw_cnrcomp_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_cw_cnrcomp_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_cw_cnrcomp_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_cw_cnrcomp_cares2blood.csv")






#################################
## CARES2 blood and t_tscale ####
#################################

# Outcome
y <- data_with_cov$t_tscale

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_t_tscale_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                      varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_t_tscale_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_t_tscale_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_t_tscale_cares2blood <- ExtractPIPs(fitkm_t_tscale_cares2blood)
write.csv(pip_t_tscale_cares2blood, "fitkm_t_tscale_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_t_tscale_cares2blood, par="beta")
TracePlot(fit=fitkm_t_tscale_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_t_tscale_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_t_tscale_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_t_tscale_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_t_tscale_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_t_tscale_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_t_tscale_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_t_tscale_cares2blood.csv")






##################################
##CARES2 blood and tm_c3scale ####
##################################

# Outcome
y <- data_with_cov$tm_c3scale

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_tm_c3scale_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                        varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_tm_c3scale_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_tm_c3scale_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_tm_c3scale_cares2blood <- ExtractPIPs(fitkm_tm_c3scale_cares2blood)
write.csv(pip_tm_c3scale_cares2blood, "fitkm_tm_c3scale_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_tm_c3scale_cares2blood, par="beta")
TracePlot(fit=fitkm_tm_c3scale_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_tm_c3scale_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_tm_c3scale_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_tm_c3scale_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_tm_c3scale_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_tm_c3scale_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_tm_c3scale_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_tm_c3scale_cares2blood.csv")




##################################
##CARES2 blood and tm_c4scale ####
##################################

# Outcome
y <- data_with_cov$tm_c4scale

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_tm_c4scale_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                        varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_tm_c4scale_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_tm_c4scale_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_tm_c4scale_cares2blood <- ExtractPIPs(fitkm_tm_c4scale_cares2blood)
write.csv(pip_tm_c4scale_cares2blood, "fitkm_tm_c4scale_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_tm_c4scale_cares2blood, par="beta")
TracePlot(fit=fitkm_tm_c4scale_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_tm_c4scale_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_tm_c4scale_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_tm_c4scale_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_tm_c4scale_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_tm_c4scale_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_tm_c4scale_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_tm_c4scale_cares2blood.csv")




###################################
## CARES2 blood and tm_c5scale ####
###################################

# Outcome
y <- data_with_cov$tm_c5scale

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_tm_c5scale_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                        varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_tm_c5scale_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_tm_c5scale_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_tm_c5scale_cares2blood <- ExtractPIPs(fitkm_tm_c5scale_cares2blood)
write.csv(pip_tm_c5scale_cares2blood, "fitkm_tm_c5scale_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_tm_c5scale_cares2blood, par="beta")
TracePlot(fit=fitkm_tm_c5scale_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_tm_c5scale_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_tm_c5scale_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_tm_c5scale_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_tm_c5scale_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_tm_c5scale_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_tm_c5scale_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_tm_c5scale_cares2blood.csv")





#####################################
## CARES2 blood and vf_cstcscale ####
#####################################

# Outcome
y <- data_with_cov$vf_cstcscale

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_vf_cstcscale_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                          varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_vf_cstcscale_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_vf_cstcscale_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_vf_cstcscale_cares2blood <- ExtractPIPs(fitkm_vf_cstcscale_cares2blood)
write.csv(pip_vf_cstcscale_cares2blood, "fitkm_vf_cstcscale_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_vf_cstcscale_cares2blood, par="beta")
TracePlot(fit=fitkm_vf_cstcscale_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_vf_cstcscale_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_vf_cstcscale_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_vf_cstcscale_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_vf_cstcscale_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_vf_cstcscale_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_vf_cstcscale_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_vf_cstcscale_cares2blood.csv")





###################################
## CARES2 blood and df_c3scale ####
###################################

# Outcome
y <- data_with_cov$df_c3scale

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_df_c3scale_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                        varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_df_c3scale_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_df_c3scale_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_df_c3scale_cares2blood <- ExtractPIPs(fitkm_df_c3scale_cares2blood)
write.csv(pip_df_c3scale_cares2blood, "fitkm_df_c3scale_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_df_c3scale_cares2blood, par="beta")
TracePlot(fit=fitkm_df_c3scale_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_df_c3scale_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_df_c3scale_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_df_c3scale_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_df_c3scale_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_df_c3scale_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_df_c3scale_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_df_c3scale_cares2blood.csv")





###################################
## CARES2 blood and cw_c3scale ####
###################################

# Outcome
y <- data_with_cov$cw_c3scale

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_cw_c3scale_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                        varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_cw_c3scale_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_cw_c3scale_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_cw_c3scale_cares2blood <- ExtractPIPs(fitkm_cw_c3scale_cares2blood)
write.csv(pip_cw_c3scale_cares2blood, "fitkm_cw_c3scale_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_cw_c3scale_cares2blood, par="beta")
TracePlot(fit=fitkm_cw_c3scale_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_cw_c3scale_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_cw_c3scale_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_cw_c3scale_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_cw_c3scale_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_cw_c3scale_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_cw_c3scale_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_cw_c3scale_cares2blood.csv")




##################################
##CARES2 blood and cw_c4scale ####
##################################

# Outcome
y <- data_with_cov$cw_c4scale

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_cw_c4scale_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                        varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_cw_c4scale_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_cw_c4scale_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_cw_c4scale_cares2blood <- ExtractPIPs(fitkm_cw_c4scale_cares2blood)
write.csv(pip_cw_c4scale_cares2blood, "fitkm_cw_c4scale_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_cw_c4scale_cares2blood, par="beta")
TracePlot(fit=fitkm_cw_c4scale_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_cw_c4scale_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_cw_c4scale_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_cw_c4scale_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_cw_c4scale_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_cw_c4scale_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_cw_c4scale_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_cw_c4scale_cares2blood.csv")

##WRAT4
##CARES2 blood and wrat4_wrss

# Outcome
y <- data_with_cov$wrat4_wrss

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_wrat4wrss_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                       varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_wrat4wrss_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_wrat4wrss_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_wrat4wrss_cares2blood <- ExtractPIPs(fitkm_wrat4wrss_cares2blood)
write.csv(pip_wrat4wrss_cares2blood, "fitkm_wrat4wrss_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1) +
  ggtitle("h(expos1 | quantiles of expos2)") +
  xlab("expos1")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_wrat4wrss_cares2blood, par="beta")
TracePlot(fit=fitkm_wrat4wrss_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_wrat4wrss_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_wrat4wrss_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_wrat4wrss_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_wrat4wrss_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_wrat4wrss_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_wrat4wrss_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1

#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_wrat4wrss_cares2blood.csv")


##CARES2 blood and wrat4_scss

# Outcome
y <- data_with_cov$wrat4_scss

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_wrat4scss_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                       varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_wrat4scss_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_wrat4scss_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_wrat4scss_cares2blood <- ExtractPIPs(fitkm_wrat4scss_cares2blood)
write.csv(pip_wrat4scss_cares2blood, "fitkm_wrat4scss_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_wrat4scss_cares2blood, par="beta")
TracePlot(fit=fitkm_wrat4scss_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_wrat4scss_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_wrat4scss_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_wrat4scss_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_wrat4scss_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_wrat4scss_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_wrat4scss_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_wratscss_cares2blood.csv")




###################################
## CARES2 blood and wrat4_spss ####
###################################

# Outcome
y <- data_with_cov$wrat4_spss

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_wrat4spss_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                       varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_wrat4spss_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_wrat4spss_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_wrat4spss_cares2blood <- ExtractPIPs(fitkm_wrat4spss_cares2blood)
write.csv(pip_wrat4spss_cares2blood, "fitkm_wrat4spss_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 12) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_wrat4spss_cares2blood, par="beta")
TracePlot(fit=fitkm_wrat4spss_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_wrat4spss_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_wrat4spss_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_wrat4spss_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_wrat4spss_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_wrat4spss_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_wrat4spss_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_wratspss_cares2blood.csv")






##################################
##CARES2 blood and wrat4_mcss ####
##################################

# Outcome
y <- data_with_cov$wrat4_mcss

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_wrat4mcss_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                       varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_wrat4mcss_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_wrat4mcss_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_wrat4mcss_cares2blood <- ExtractPIPs(fitkm_wrat4mcss_cares2blood)
write.csv(pip_wrat4mcss_cares2blood, "fitkm_wrat4mcss_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1,
             labeller = labeller(variable1 = metal_names,
                                 variable2 = metal_names)) +
  ggtitle("h(Exposure 1 | Quantiles of Exposure 2)") +
  xlab("Exposure 1")+
  ylab("Estimate") +
  theme_bw(base_size = 12) +
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_wrat4mcss_cares2blood, par="beta")
TracePlot(fit=fitkm_wrat4mcss_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_wrat4mcss_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_wrat4mcss_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_wrat4mcss_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_wrat4mcss_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_wrat4mcss_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_wrat4mcss_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1


#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_wratmcss_cares2blood.csv")



###################################
## CARES2 blood and wrat4_rcss ####
###################################

# Outcome
y <- data_with_cov$wrat4_rcss

# Covariates (should be numerical)
X <- data_with_cov[,c('PRQs', 'Factor1', 'Factor2')]

# Chemicals
Z <- data_with_cov[, c('log_bm_mn1', 'log_bm_pb1', 'log_bm_cd1', 'log_bm_hg1')]


#####Plot of predictor-response function for separate chemical#############################
set.seed(1)
fitkm_wrat4rcss_cares2blood <- kmbayes(y = y, Z = as.data.frame((Z)), X = as.data.frame((X)), iter = 4000, family = "gaussian",verbose = T, 
                                       varsel = TRUE)

pred.resp.univar <- PredictorResponseUnivar(fit = fitkm_wrat4rcss_cares2blood)
pred.resp.bivar<- PredictorResponseBivar(fit = fitkm_wrat4rcss_cares2blood)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(pred.resp.df= 
                                                         pred.resp.bivar,   Z = Z, both_pairs=TRUE, 
                                                       qs = c(0.25, 0.5, 0.75))

ggplot(pred.resp.univar, aes(z, est, ymin = est - 1.96*se, ymax = est + 1.96*se)) + 
  geom_smooth(stat = "identity") +  facet_wrap(~ variable) + ylab("h(z)")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16))  # Adjust size of y-axis title
dev.off()


pip_wrat4rcss_cares2blood <- ExtractPIPs(fitkm_wrat4rcss_cares2blood)
write.csv(pip_wrat4rcss_cares2blood, "fitkm_wrat4rcss_cares2blood.csv", row.names = FALSE) #the probability that a particular predictor or variable
#is included in the model after fitting the data.Helps to assess which predictors are truly influential on the outcome.

##Visualize the bivariate exposure-response function for two predictors, where all of the other#######
##predictors are fixed at a particular precentile.
#pred.resp.bivar <- PredictorResponseBivar(fit = fitkm_fsiq_marietta_inutero, min.plot.dist = 1)
pred.resp.bivar.levels <- PredictorResponseBivarLevels(
  pred.resp.df = pred.resp.bivar, Z = Z, qs = c(0.1, 0.5, 0.9))

ggplot(pred.resp.bivar.levels, aes(z1, est)) + 
  geom_smooth(aes(col = quantile), stat = "identity") + 
  facet_grid(variable2 ~ variable1) +
  ggtitle("h(expos1 | quantiles of expos2)") +
  xlab("expos1")+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16), # Adjust size of y-axis title
    plot.title = element_text(size = 16)  # Adjust size and centering of the plot title
  )

#######################Investigate model convergence####################
TracePlot(fit=fitkm_wrat4rcss_cares2blood, par="beta")
TracePlot(fit=fitkm_wrat4rcss_cares2blood, par="sigsq.eps")
TracePlot(fit=fitkm_wrat4rcss_cares2blood, par="r", comp=1)


######################################estimating h##################
##h represents the combined influence of the predictors on the outcome, and its form can capture
##complex, non-linear relationships. Reflects uncertainty about the exact relationship between
##predictors and the outcome

med_vals<- apply(Z, 2, median) 
Znew<- matrix(med_vals, nrow=1)
h_est<- ComputePostmeanHnew(fitkm_wrat4rcss_cares2blood, Znew=Znew, method="exact") #estimates the posterior mean of h
post_mean<- h_est$postmean #109.0615 #best estimate of the outcome corresponding to the Znew based on the posterior distribution
post_sd<-sqrt(h_est$postvar) #3.899611



#################Summary statistics of the predictor-response function#########
X_matrix<- as.matrix(X)

risks.overall <- OverallRiskSummaries(fit = fitkm_wrat4rcss_cares2blood, y = y, Z = Z, X = X_matrix, 
                                      qs = seq(0.25, 0.75, by = 0.05), 
                                      q.fixed = 0.5, method = "exact")
risks.overall

write.csv(risks.overall, "risks.overall_wrat4rcss_cares2blood.csv", row.names = FALSE)

ggplot(risks.overall, aes(quantile, est, ymin = est - 1.96*sd, ymax = est + 1.96*sd)) + geom_pointrange()+
  theme(
    axis.text.x = element_text(size = 14),  # Adjust size of x-axis labels
    axis.text.y = element_text(size = 14),  # Adjust size of y-axis labels
    axis.title.x = element_text(size = 16), # Adjust size of x-axis title
    axis.title.y = element_text(size = 16)  # Adjust size of y-axis title
  )
dev.off()

##########################Contribution of a individual predictors to the response##############
risks.singvar <- SingVarRiskSummaries(fit = fitkm_wrat4rcss_cares2blood, y = y, Z = Z, X = X_matrix,
                                      qs.diff = c(0.25, 0.75), 
                                      q.fixed = c(0.25, 0.50, 0.75),
                                      method = "exact")
risks.singvar
write.csv(risks.singvar, "risks.singvar_wrat4rcss_cares2blood.csv", row.names = FALSE)
ggplot(risks.singvar, aes(variable, est, ymin = est - 1.96*sd, 
                          ymax = est + 1.96*sd, col = q.fixed)) + 
  geom_pointrange(position = position_dodge(width = 0.75)) + 
  theme_classic(base_size = 14)+
  theme(
    axis.text.x = element_text(size = 16),  # Adjust x-axis text size
    axis.text.y = element_text(size = 16),  # Adjust y-axis text size
    axis.title.x = element_text(size = 18), # Adjust x-axis title size
    axis.title.y = element_text(size = 18), # Adjust y-axis title size
    plot.title = element_text(size = 20, hjust = 0.5) # Adjust title size if needed
  ) +
  coord_flip()

dev.off()


#############################PSRF######################################
##potential scale reduction factor (psrf) to assess the convergence of the chains. to determine
##whether the chains have converged to the target distribution and whether they are mixing well.
##It compares the variance within each chain to the variance between chains
##The goal is for the chains to converge to the same distribution, so the variances should become similar over time.
##Ideally close to 1



#single run of 4000 observations from bkmr package. enable parallel processing (up to 4 simultaneous processes here)
set.seed(11)
system.time(kmfit <- suppressMessages(kmbayes(y = y, Z = Z, X = X_matrix, iter = 4000, verbose = FALSE, varsel = FALSE)))

#4 runs of 1000 observations from bkmrhat package
set.seed(12)
system.time(kmfit5 <- suppressMessages(kmbayes_parallel(nchains=4, y = y, Z = Z, X = X_matrix, iter = 1000, verbose = FALSE, varsel = FALSE)))

# Using rstan functions
singlediag = kmbayes_diagnose(kmfit, warmup=1000, digits_summary=2)
# Using rstan functions (multiple chains enable R-hat)
multidiag = kmbayes_diagnose(kmfit5, warmup=1000, digits_summary=2)

# using coda functions to assess convergence and calculate diagnostics like R-hat.
kmfitcoda = as.mcmc(kmfit, iterstart = 1)
kmfit5coda = as.mcmc.list(kmfit5, iterstart = 1)

# single chain trace plot
traceplot(kmfitcoda)
dev.off()
# multiple chain trace plot
traceplot(kmfit5coda)
dev.off()
# multiple cross-correlation plot to examine correlations between different chains. low cross-correlation indicates good mixing.
crosscorr(kmfit5coda)

crosscorr.plot(kmfit5coda)

# multiple chain trace plot
#autocorr(kmfit5coda) # lots of output
autocorr.plot(kmfit5coda)

# Gelman's r-hat using coda estimator (diagnostics for convergence)
#R-hat value close to 1 indicates that the chains have likely converged.
rhat<-gelman.diag(kmfit5coda)
rhat_values <- rhat$psrf
rhat_df <- as.data.frame(rhat_values)
write.csv(rhat_df, "rhat_wratrcss_cares2blood.csv")




