//=====================================================================
//	MAIN FUNCTION
//=====================================================================

void master(fp timeinst, fp *initvalu, fp *parameter, fp *finavalu, int mode) {

  //=====================================================================
  //	VARIABLES
  //=====================================================================

  // counters
  int i;

  // intermediate output on host
  fp JCaDyad;
  fp JCaSL;
  fp JCaCyt;

  // offset pointers
  int initvalu_offset_batch; //
  int initvalu_offset_ecc;   // 46 points
  int parameter_offset_ecc;
  int initvalu_offset_Dyad; // 15 points
  int parameter_offset_Dyad;
  int initvalu_offset_SL; // 15 points
  int parameter_offset_SL;
  int initvalu_offset_Cyt; // 15 poitns
  int parameter_offset_Cyt;

  // module parameters
  fp CaDyad; // from ECC model, *** Converting from [mM] to [uM] ***
  fp CaSL;   // from ECC model, *** Converting from [mM] to [uM] ***
  fp CaCyt;  // from ECC model, *** Converting from [mM] to [uM] ***

  // thread counters
  // ecc function
  initvalu_offset_ecc = 0; // 46 points
  parameter_offset_ecc = 0;
  ecc(timeinst, initvalu, initvalu_offset_ecc, parameter, parameter_offset_ecc,
      finavalu, 0);

  // cam function for Dyad
  initvalu_offset_Dyad = 46; // 15 points
  parameter_offset_Dyad = 1;
  CaDyad = initvalu[35] *
           1e3; // from ECC model, *** Converting from [mM] to [uM] ***
  JCaDyad = cam(timeinst, initvalu, initvalu_offset_Dyad, parameter,
                parameter_offset_Dyad, finavalu, 0, CaDyad);

  // cam function for SL
  initvalu_offset_SL = 61; // 15 points
  parameter_offset_SL = 6;
  CaSL = initvalu[36] *
         1e3; // from ECC model, *** Converting from [mM] to [uM] ***
  JCaSL = cam(timeinst, initvalu, initvalu_offset_SL, parameter,
              parameter_offset_SL, finavalu, 0, CaSL);

  // cam function for Cyt
  initvalu_offset_Cyt = 76; // 15 poitns
  parameter_offset_Cyt = 11;
  CaCyt = initvalu[37] *
          1e3; // from ECC model, *** Converting from [mM] to [uM] ***
  JCaCyt = cam(timeinst, initvalu, initvalu_offset_Cyt, parameter,
               parameter_offset_Cyt, finavalu, 0, CaCyt);

  //=====================================================================
  //	FINAL KERNEL
  //=====================================================================

  // final adjustments
  fin(initvalu, initvalu_offset_ecc, initvalu_offset_Dyad, initvalu_offset_SL,
      initvalu_offset_Cyt, parameter, finavalu, 0, JCaDyad, JCaSL, JCaCyt);

  //=====================================================================
  //	COMPENSATION FOR NANs and INFs
  //=====================================================================

  // make sure function does not return NANs and INFs
  for (i = 0; i < EQUATIONS; i++) {
    if (isnan(finavalu[i]) == 1) {
      finavalu[i] = 0.0001; // for NAN set rate of change to 0.0001
    } else if (isinf(finavalu[i]) == 1) {
      finavalu[i] = 0.0001; // for INF set rate of change to 0.0001
    }
  }
}
