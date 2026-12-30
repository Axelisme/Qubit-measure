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

**Load** accepts only Native major 4 files. For earlier formats, keep the original and check the [offline tools](../../migrations/README.md#choose-a-migration) for that experiment. A matching experiment tag alone does not make a file readable.

Hover over the top-level experiment tab to see whether the data came from the current Run or was loaded from a file, and from which file. When recorded, the tooltip also shows the original Entry and Point and the full Run ID. This information does not change when you switch entries or points. You do not need to click **Analyze** first.

## Place flux lines

A flux map gives a calibration once you know its half- and integer-flux biases. The flux dependence experiments have four settings on the **Analysis** page:

- **Integer-flux guess** and **Half-flux guess** start from the calibration captured with that Run, moved by whole periods to lie near the center of the scan. Enter them in the source's own unit. Clear either one to see only the map.
- **Auto align** searches 5% of the scanned range on each side of each guess for the bias about which the map is mirrored. Turn it off to use the guesses as they are.
- **Align on** chooses what the search compares. **Complex IQ** suits most data. Choose **Magnitude** if the readout phase drifts during the scan. It does not change the map itself.

If both biases are found or entered, the map marks them and gives the period, and Analyze proposes the calibration. The map keeps the scanned range, so a position entered outside it has no line; its value is in the figure text. If a guess is blank, only the map appears. If Auto align does not find a bias, the text below the map starts with **Not aligned**. It names the flux, where the search looked and what it compared, and nothing is proposed. Move the guess, change **Align on**, or turn off **Auto align** and enter both positions. Then click **Analyze** again; you do not need a new Run. Auto align needs evenly spaced biases, with at least three measured on each side of the bias.

Check both lines by eye before you apply the calibration. Mirror symmetry does not tell half flux from integer flux. If the two are exchanged, exchange the two guesses.

The Mux flux maps add **Tone**, the original index of the qubit to analyze. Their guesses start blank, and a blank guess uses the calibration that Run captured for that tone. Analyze one tone, apply its calibration, then enter the next tone.

## Review and apply calibrations

If analysis proposes calibrations, check the plots, current values, proposed values, and destinations in that page's **Writeback preview**. The preview resolves proposals using the source of the Run or loaded result. The write goes to the entry or point active when you click the button. Check the preview again after switching destinations.

Deselect any proposals you do not want and click **Apply Selected**. Proposals are not applied until you click the button. A preselected proposal is not necessarily suitable for your use. Check which rows were written. If a write fails, check the error and which rows were written before deciding what to do. To recalculate the defaults of an open form using the calibrations you just applied, return to **Run** and click **Defaults**.

## Save results

On the **Data** page, check the Run, analysis outputs, and preview paths. Click **Save All** to write everything listed. Saving again rewrites the same files. Check each item's status and path afterward. If a save fails, check that item's error. An item is saved only when its status shows **Saved**.

The comment belongs to one Run and is stored in its `data.h5`. After editing it, click **Save All** again. If you open an existing file, its data and comment stay unchanged; **Save All** writes new analysis next to that file.

**Apply Selected** writes the selected calibration proposals. It does not save Runs or analysis outputs. **Save All** saves the data and outputs. It does not apply calibration proposals.
