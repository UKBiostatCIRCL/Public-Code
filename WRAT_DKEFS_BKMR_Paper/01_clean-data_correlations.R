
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

cares1<- read.csv("misc files from CK/R/CARES1.csv", header=TRUE, stringsAsFactors = FALSE)
cares2_1<- read.csv("misc files from CK/R/CARES2.csv", header=TRUE, stringsAsFactors = FALSE)
cares2addvar<- read.csv('CARES2AdditionalVariables.csv', header=TRUE, stringsAsFactors = FALSE)
cares2<- merge(cares2_1, cares2addvar, by=c('record_id'))

cares<- merge(cares1, cares2, by=c('record_id'))

## Import already-created objects
load("misc files from CK/R/environment 082825.RData")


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


##Correlations between CARES1 and 2 in blood, hair, toenail with the outcome
#blood
df_corr<- cares%>%
  select(blood_mn_result, blood_pb_result, whole_blood_cd, blood_hg_result, bm_mn1, bm_pb1, bm_hg1, bm_cd1,
         tm_cnlcomp, tm_c4scale, tm_c5scale, vf_lftcscale, vf_cftscale, vf_cstcscale, df_combocomp, df_c3scale,
         t_tscale, cw_c3scale, cw_c4scale, cw_cnrcomp, wrat4_wrss, wrat4_scss, wrat4_spss, wrat4_mcss, wrat4_rcss)


cor(df_corr, use="complete.obs")
corr_mat<- round(cor(df_corr),2)
melted_corr_mat<- melt(corr_mat)
ggplot(data=melted_corr_mat, aes(x=Var1, y=Var2, fill=value))+geom_tile()
x<-ggplot(data=melted_corr_mat, aes(x=Var1, y=Var2, fill=value))+geom_tile()+geom_text(aes(Var2, Var1, label=value), color="black", size=4)
x+theme(axis.text.x = element_text(size=6))

library(Hmisc)
res2<- rcorr(as.matrix(df_corr))
res2
res2$r  #To extrac the correlation coefficients
res2$P  #To extract p-values

flattenCorrMatrix <- function(cormat, pmat) {
  ut <- upper.tri(cormat)
  data.frame(
    row = rownames(cormat)[row(cormat)[ut]],
    column = rownames(cormat)[col(cormat)[ut]],
    cor  =(cormat)[ut],
    p = pmat[ut]
  )
}

table_chgo<-flattenCorrMatrix(res2$r, res2$P) # 4 columns: column 1: variable 1 for the correlation test, column 2: variable 2 for the correlation test, column 3:the correlation coefficients, column 4: p -values
write.csv(table_chgo, "cares1and2bloodwithdkefsandwrat4.csv")

res2$P[is.na(res2$P)] <- 1

library(corrplot)
corrplot(res2$r, type="upper", order="original", 
         p.mat = res2$P, sig.level = 0.05, insig = "blank")


#hair
df_corr<- cares%>%
  select(hair_result_mn, hair_result_pb, hair_result_as, hair_result_cd,
         hm_mn, hm_pb, hm_as, hm_cd, hm_mg, hm_al, hm_v, hm_cr, hm_co, hm_ni, hm_cu, hm_zn, hm_se, hm_mo, hm_sn, hm_sb,hm_cs, hm_ba, hm_tl,
         tm_cnlcomp, tm_c4scale, tm_c5scale, vf_lftcscale, vf_cftscale, vf_cstcscale, df_combocomp, df_c3scale,
         t_tscale, cw_c3scale, cw_c4scale, cw_cnrcomp, wrat4_wrss, wrat4_scss, wrat4_spss, wrat4_mcss, wrat4_rcss)


cor(df_corr, use="complete.obs")
corr_mat<- round(cor(df_corr),2)
melted_corr_mat<- melt(corr_mat)
ggplot(data=melted_corr_mat, aes(x=Var1, y=Var2, fill=value))+geom_tile()
x<-ggplot(data=melted_corr_mat, aes(x=Var1, y=Var2, fill=value))+geom_tile()+geom_text(aes(Var2, Var1, label=value), color="black", size=4)
x+theme(axis.text.x = element_text(size=6))

library(Hmisc)
res2<- rcorr(as.matrix(df_corr))
res2
res2$r  #To extrac the correlation coefficients
res2$P  #To extract p-values

flattenCorrMatrix <- function(cormat, pmat) {
  ut <- upper.tri(cormat)
  data.frame(
    row = rownames(cormat)[row(cormat)[ut]],
    column = rownames(cormat)[col(cormat)[ut]],
    cor  =(cormat)[ut],
    p = pmat[ut]
  )
}

table_chgo<-flattenCorrMatrix(res2$r, res2$P) # 4 columns: column 1: variable 1 for the correlation test, column 2: variable 2 for the correlation test, column 3:the correlation coefficients, column 4: p -values
write.csv(table_chgo, "cares1and2hairwithdkefsandwrat4.csv")

res2$P[is.na(res2$P)] <- 1

library(corrplot)
corrplot(res2$r, type="upper", order="original", 
         p.mat = res2$P, sig.level = 0.05, insig = "blank")


#toenail
df_corr<- cares%>%
  select(bio_nail_mn, bio_nail_pb, bio_nail_as, bio_nail_cd,
         tn_mn_ug_g, tn_as_ug_g, tn_pb_ug_g, tn_cr_ug_g, tn_cd_ug_g,
         tm_cnlcomp, tm_c4scale, tm_c5scale, vf_lftcscale, vf_cftscale, vf_cstcscale, df_combocomp, df_c3scale,
         t_tscale, cw_c3scale, cw_c4scale, cw_cnrcomp, wrat4_wrss, wrat4_scss, wrat4_spss, wrat4_mcss, wrat4_rcss)


cor(df_corr, use="complete.obs")
corr_mat<- round(cor(df_corr),2)
melted_corr_mat<- melt(corr_mat)
ggplot(data=melted_corr_mat, aes(x=Var1, y=Var2, fill=value))+geom_tile()
x<-ggplot(data=melted_corr_mat, aes(x=Var1, y=Var2, fill=value))+geom_tile()+geom_text(aes(Var2, Var1, label=value), color="black", size=4)
x+theme(axis.text.x = element_text(size=6))

library(Hmisc)
res2<- rcorr(as.matrix(df_corr))
res2
res2$r  #To extrac the correlation coefficients
res2$P  #To extract p-values

flattenCorrMatrix <- function(cormat, pmat) {
  ut <- upper.tri(cormat)
  data.frame(
    row = rownames(cormat)[row(cormat)[ut]],
    column = rownames(cormat)[col(cormat)[ut]],
    cor  =(cormat)[ut],
    p = pmat[ut]
  )
}

table_chgo<-flattenCorrMatrix(res2$r, res2$P) # 4 columns: column 1: variable 1 for the correlation test, column 2: variable 2 for the correlation test, column 3:the correlation coefficients, column 4: p -values
write.csv(table_chgo, "cares1and2toenailwithdkefsandwrat4.csv")

res2$P[is.na(res2$P)] <- 1

library(corrplot)
corrplot(res2$r, type="upper", order="original", 
         p.mat = res2$P, sig.level = 0.05, insig = "blank")

