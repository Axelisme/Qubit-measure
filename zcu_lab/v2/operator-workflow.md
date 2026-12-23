**Readers:** operator, agent. Open experiments in Measure GUI, update form sources, apply calibrations, and save data.

# Measure GUI operator workflow

## Open an experiment and set up the form

Click **Entry…** on the toolbar to open the entry that contains the experiment. To measure a point, select it in the same window and click **Switch to selected**. If you do not switch to a point, the GUI uses the entry's Global.

Select the experiment from **New Tab**. When the tab opens, Measure fills the form from the loaded parameters, aliases, and modules and the device values it already has. Opening a tab does not query instruments.

Switching points, changing sources, or writing back calibrations does not refresh an open form. On the **Run** page, choose:

- **Defaults** asks you to confirm. If you agree, Measure reads connected instruments, then recomputes the initial values and discards your edits. Use this to make newly calibrated values the defaults.
- **Refresh** reads connected instruments, updates the available options, and revalidates the form. It keeps entered values, selections, and expressions as written. It evaluates expressions using the new sources but does not recalculate numbers you entered directly.

If no instruments are connected, neither button checks whether hardware is busy. Otherwise, an active Run, workflow, or device operation blocks the read. The dialog names the operation, and the form stays unchanged. Wait for the operation to finish before retrying. If an instrument fails to respond, the dialog names it and shows the error. Fix its connection or disconnect it in **Device** before retrying.

Follow the experiment's **Guide** to complete the required calibrations and check the fields before clicking **Run**. To fit or inspect results, click **Analyze** on the **Analysis** page if available. If the experiment also has **Post-Analysis**, finish **Analyze** first. Then follow the experiment guide to decide whether to click **Run Post-Analysis**.

Hover over the top-level experiment tab to see whether the data came from the current Run or was loaded from a file, and from which file. When recorded, the tooltip also shows the original Entry and Point and the full Run ID. This information does not change when you switch entries or points. You do not need to click **Analyze** first.

## Place flux lines

A flux map gives a calibration once you know its half- and integer-flux biases. One-tone and Two-tone flux dependence have four settings on the **Analysis** page:

- **Integer-flux guess** and **Half-flux guess** start from the calibration captured with that Run, moved by whole periods to lie in the scan. Enter them in the source's own unit. Clear either one to see only the map.
- **Auto align** searches 5% of the scanned range on each side of each guess for the bias about which the map is mirrored. Turn it off to use the guesses as they are.
- **Align on** chooses what the search compares. **Complex IQ** suits most data. Choose **Magnitude** if the readout phase drifts during the scan. The figure is the same for both.

If both biases are found or entered, the map marks them and gives the period, and Analyze proposes the calibration. Otherwise the text below the map starts with **Not aligned**. It names the flux, where the search looked and what it compared, and nothing is proposed. Move the guess, change **Align on**, or turn off **Auto align** and enter both positions. Then click **Analyze** again; you do not need a new Run. Auto align needs evenly spaced biases, with at least three measured on each side of the bias.

Check both lines by eye before you apply the calibration. Mirror symmetry does not tell half flux from integer flux. If the two are exchanged, exchange the two guesses.

The Mux flux experiments open the Measure flux picker instead. Click near a line to select it, move the pointer to preview the new position, then click again to place the line. You can also enter a position in **Half:** or **Integer:** in the device's native units and press Enter. **Conjugate Line** moves both lines by the same amount. **Swap Lines** exchanges their roles. **Auto Align** searches for nearby positions with lower mirror loss. Both compare the measured complex IQ at mirrored biases, including the background. If the readout phase drifts during the scan, check the lines by eye.

With Enter, the lines can be arbitrarily close but cannot coincide. The picker leaves invalid text in a red field and shows the reason in the status and tooltip. Enter only moves the lines. Click **Done** to produce the analysis result, or **Cancel** to leave without one.

## Review and apply calibrations

If analysis proposes calibrations, check the plots, current values, proposed values, and destinations in that page's **Writeback preview**. The preview resolves proposals using the source of the Run or loaded result. The write goes to the entry or point active when you click the button. Check the preview again after switching destinations.

Deselect any proposals you do not want and click **Apply Selected**. Proposals are not applied until you click the button. A preselected proposal is not necessarily suitable for your use. Check which rows were written. If a write fails, check the error and which rows were written before deciding what to do. To recalculate the defaults of an open form using the calibrations you just applied, return to **Run** and click **Defaults**.

## Save results

On the **Data** page, check the Run, analysis outputs, and preview paths. Click **Save** for an item, or **Save All** to save every item that is not already **Saved**. Check each item's status and actual path afterward. If a save fails, check that item's error. An item is saved only when its status shows **Saved**.

**Apply Selected** writes the selected calibration proposals. It does not save Runs or analysis outputs. **Save** saves the data and outputs. It does not apply calibration proposals.
