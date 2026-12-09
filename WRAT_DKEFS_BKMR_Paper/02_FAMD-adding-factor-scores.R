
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



##cluster the covariates
library(pls)
library("FactoMineR")
library("factoextra")

#Can't have missing values when running prcomp()
cares_df<- cares
cares_df<- cares_df[!is.na(cares_df$full_2_iq),] #missing n=2
cares_df<- cares_df[!is.na(cares_df$child_gender),] #missing n=0
cares_df<- cares_df[!is.na(cares_df$bw),] #missing n=28
cares_df<- cares_df[!is.na(cares_df$cotinine),] #missing n=112
cares_df<- cares_df[!is.na(cares_df$sc_result),] #missing n=247
cares_df<- cares_df[!is.na(cares_df$serum_ferritin.x),] #missing n=132
cares_df<- cares_df[!is.na(cares_df$community),]#missing n=0
cares_df<- cares_df[!is.na(cares_df$rel_frust_t_score),] #missing n=2
cares_df<- cares_df[!is.na(cares_df$comm_t_score),] #missing n=2
cares_df<- cares_df[!is.na(cares_df$schl_satis_t_score),] #missing n=2
cares_df<- cares_df[!is.na(cares_df$attach_t_score),] #missing n=2
cares_df<- cares_df[!is.na(cares_df$involve_t_score),] #missing n=2
cares_df<- cares_df[!is.na(cares_df$disc_prac_t_score),] #missing n=2
cares_df<- cares_df[!is.na(cares_df$parent_conf_t_score),] #missing n=2
cares_df<- cares_df[!is.na(cares_df$wrat4_wrss),] #missing n=197
cares_df<- cares_df[!is.na(cares_df$wrat4_scss),] #missing n=197
cares_df<- cares_df[!is.na(cares_df$wrat4_spss),] #missing n=197
cares_df<- cares_df[!is.na(cares_df$wrat4_mcss),] #missing n=197
cares_df<- cares_df[!is.na(cares_df$wrat4_rcss),] #missing n=197
cares_df<- cares_df[!is.na(cares_df$tm_c4scale),] #missing n=246
cares_df<- cares_df[!is.na(cares_df$blood_mn_result),]#missing n=117
#the numbers come down to 196 after this... might have to impute.
###Impute missing values ####
library(haven)
library(mice)
library(VIM)
library(missForest)


cares_df_sel<- cares_df[c("record_id", "full_2_iq", "child_gender", "community", 
                          "blood_mn_result", "blood_pb_result", "whole_blood_cd", "blood_hg_result", "bm_cd1", "bm_hg1", "bm_mn1", "bm_pb1",
                          "hair_result_mn", "hair_result_cd", "hair_result_as", "hair_result_pb", "hm_mg", "hm_al", "hm_v", "hm_cr", "hm_mn", "hm_co", "hm_ni", "hm_cu", "hm_zn", "hm_as", "hm_se", "hm_mo", "hm_cd", "hm_sn", "hm_sb", "hm_cs", "hm_ba", "hm_tl", "hm_pb",
                          "bio_nail_mn", "bio_nail_as", "bio_nail_pb", "bio_nail_cd", "tn_cd_ug_g", "tn_pb_ug_g", "tn_cr_ug_g", "tn_mn_ug_g", "tn_as_ug_g",
                          "cotinine", "serum_fe", "serum_ferritin.x", "serum_ferritin.y", "sc_result", "bw",
                          "involve_t_score", "attach_t_score", "schl_satis_t_score", "rel_frust_t_score", "disc_prac_t_score", "comm_t_score",
                          "tm_cnlcomp", "vf_lftcscale", "vf_cftscale", "df_combocomp","cw_cnrcomp", "t_tscale", 
                          "tm_c3scale",
                          "tm_c4scale", "tm_c5scale", "vf_cstcscale", "df_c3scale", "cw_c3scale", "cw_c4scale",
                          "wrat4_wrss", "wrat4_scss", "wrat4_spss", "wrat4_mcss", "wrat4_rcss")]


cares_df_sel$record_id<-as.numeric(cares_df_sel$record_id)

cares_df_sel_imp <- missForest(cares_df_sel) 

print(cares_df_sel_imp$ximp)

cares_df_sel_imp_df<- cares_df_sel_imp$ximp
write.csv(cares_df_sel_imp_df, "cares_df_sel_imp_df.csv")
cares_df_sel_imp_df<- read.csv('cares_df_sel_imp_df.csv', header=TRUE, stringsAsFactors = FALSE)

#cares_df_sel_imp_df<- cares_df_sel_imp_df[,-1] #remove record_id column for the graph

cares_df_sel_imp_df$child_gender <- factor(cares_df_sel_imp_df$child_gender, levels = c("0", "1"), labels = c("Female", "Male"))
cares_df_sel_imp_df$community <- factor(cares_df_sel_imp_df$community, levels = c("1", "2", "3"), labels = c("Cambridge", "Marietta", "EL"))



##CARES1 blood and D-KEFS
cares1blooddkefs<- cares_df_sel_imp_df%>%
  select(full_2_iq, child_gender, community, cotinine, bw, serum_ferritin.x, involve_t_score, attach_t_score, schl_satis_t_score, rel_frust_t_score, disc_prac_t_score, comm_t_score)





res.famd <- FAMD(cares1blooddkefs, graph = FALSE, ncp=3)

eig.val <- get_eigenvalue(res.famd)
head(eig.val)
fviz_screeplot(res.famd)

var <- get_famd_var(res.famd)
var

# Coordinates of variables
head(var$coord)
# Cos2: quality of representation on the factore map
head(var$cos2)
# Contributions to the  dimensions
head(var$contrib)


########The following figure shows the correlation between variables- both quantitative and qualitative variables- and the principal dimensions as well as,
########the contribution of variables to the dimensions 1 and 2. 
# Plot of variables
fviz_famd_var(res.famd, repel = TRUE)
# Contribution to the first dimension
fviz_contrib(res.famd, "var", axes = 1)
# Contribution to the second dimension
fviz_contrib(res.famd, "var", axes = 2)
# Contribution to the third dimension
fviz_contrib(res.famd, "var", axes = 3)
# Contribution to the fourth dimension
fviz_contrib(res.famd, "var", axes = 4)
# Contribution to the fifth dimension
fviz_contrib(res.famd, "var", axes = 5)
#The red dashed line on the graph above indicates the expected average values, if the contributions were uniform.

quanti.var <- get_famd_var(res.famd, "quanti.var")
quanti.var 

fviz_famd_var(res.famd, "quanti.var", repel = TRUE,
              col.var = "black")
#This graph of variables (correlation circle) shows the relationship between variables, the quality of the representation of
#variables, as well as the correlation between variables and the dimensions. 
#The most contributing quantitative variables can be highlighted on the scatter plot using this:
fviz_famd_var(res.famd, "quanti.var", col.var = "contrib", 
              gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
              repel = TRUE)

# Color by cos2 values: quality on the factor map
fviz_famd_var(res.famd, "quanti.var", col.var = "cos2",
              gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"), 
              repel = TRUE)
#If a variable is well represented by two dimensions, the sum of the cos2 is closed to 1 (like parent_conf_t_score?). For some of the items, 
#more than 2 dimensions might be required to perfectly represent the data. 



quali.var <- get_famd_var(res.famd, "quali.var")
quali.var 

fviz_famd_var(res.famd, "quali.var", col.var = "contrib", 
              gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07")
)



ind <- get_famd_ind(res.famd)
ind

fviz_famd_ind(res.famd, col.ind = "cos2", 
              gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
              repel = TRUE)

##the qualitative variable categories are shown in black.
fviz_famd_var(res.famd, repel = TRUE, labelsize=6)  ##To view all variables and made the font bigger



##factor analysis
library(parameters)

n_factors(cares1blooddkefs, type="PCA", algorithm = "pc")



famd_result_3 <- FAMD(cares1blooddkefs, ncp = 3, graph = FALSE)
# Extract coordinates
ind_coord_3 <- famd_result_3$ind$coord
write.csv(ind_coord_3, "generated_data/cluster3_cares1bloodandkefs.csv")

X<- cares1blooddkefs[1:12]

X$child_gender<- as.numeric(X$child_gender)
X$community<-as.numeric(X$community)

X_std<- scale(X)

nfactors(as.data.frame(X_std), fm = "minres", ylim = c(0, 100))

pca <- prcomp(X_std, center=TRUE, scale= TRUE)
summary(pca) # To see the proportion of variance explained by each principal component

# Scree plot to visualize the importance of each component
screeplot(pca, main = "Scree Plot")

biplot(pca)

eigenvalues<- (pca$sdev)^2
print(eigenvalues)

# Proportion of variance explained
proportion_variance_explained <- eigenvalues / sum(eigenvalues)
# Print proportion of variance explained
print(proportion_variance_explained)

plot(eigenvalues, type = 'b', main = 'Scree Plot', xlab = 'Component Number', ylab = 'Eigenvalue')
proportion_variance_explained <- eigenvalues / sum(eigenvalues)
cumulative_variance <- cumsum(proportion_variance_explained)

# Plotting cumulative variance
plot(cumulative_variance, type = 'b', main = 'Cumulative Explained Variance', xlab = 'Number of Components', ylab = 'Cumulative Proportion of Variance Explained')
components_to_retain <- sum(eigenvalues > 1)
components_to_retain ##5


# Loadings of the principal components
pca_loadings <- pca$rotation
print(pca_loadings)

set.seed(123)  # For reproducibility
kmeans_result <- kmeans(pca_loadings, centers = 3)

# Print cluster assignments
cluster_assignments <- kmeans_result$cluster
print(cluster_assignments)

##############################################
##Manually assign the covariates (confirmatory factor analysis)
library(lavaan)
library(semTools)
library(ggplot2)

cares_df_sel_imp_df<- read.csv('cares_df_sel_imp_df.csv', header=TRUE, stringsAsFactors = FALSE)

# Convert categorical variables to appropriate types
cares_df_sel_imp_df <- cares_df_sel_imp_df %>%
  mutate(
    child_gender = factor(child_gender),                     # Binary categorical
    community = factor(community, ordered = TRUE)  # Ordinal categorical
  )

#specify CFA model
model <- '
  PRQs =~ disc_prac_t_score + schl_satis_t_score + rel_frust_t_score + involve_t_score + comm_t_score + attach_t_score
  Factor1 =~ community + full_2_iq + cotinine
  Factor2 =~ bw + child_gender + serum_ferritin.x
'

# Only include observed variables that are categorical and used in the model
categorical_vars <- c("child_gender", "community")

fit <- cfa(model, data = cares_df_sel_imp_df, ordered = categorical_vars, estimator = "WLSMV", orthogonal = TRUE,
           orthogonal.x = TRUE,
           orthogonal.y = TRUE,
           do.fit = TRUE,
           control = 
             list(
               eval.max = 500L,
               iter.max = 500L,
               trace = 0L,
               abs.tol = (.Machine$double.eps * 10),
               rel.tol = 1e-9, # 1e-10 seems 'too strict'
               x.tol = 1.5e-8,
               step.min = 2.2e-14,
               em.h1.iter.max = 8e+10),
           verbose = TRUE,
           meanstructure = TRUE) ##all the details basically to increase the iterations

inspect(fit, "std")$lambda  # standardized loadings

summary(fit, fit.measures = TRUE, rsquare = TRUE, standardized = TRUE)

factor_scores <- lavPredict(fit)

data_with_cov <- cbind(cares_df_sel_imp_df, factor_scores)

write.csv(data_with_cov, "generated_data/cares1_data_with_cov.csv")
