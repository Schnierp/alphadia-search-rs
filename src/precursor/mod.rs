pub struct Precursor {
    pub precursor_idx: usize,
    pub mz: f32,
    pub mz_library: f32,
    pub rt: f32,
    pub rt_library: f32,
    /// Predicted or calibrated 1/K0 ion mobility value.  Zero for
    /// non-timsTOF instruments.
    pub mobility: f32,
    pub naa: u8,
    /// Precursor charge state (default 2 if not supplied).
    pub charge: u8,
    /// Library isotope intensities (relative, e.g. [1.0, 0.5, 0.2, 0.1]).
    /// Used for MS1 envelope scoring.
    pub isotope_intensity: Vec<f32>,
    pub fragment_mz: Vec<f32>,
    pub fragment_mz_library: Vec<f32>,
    pub fragment_intensity: Vec<f32>,
    pub fragment_cardinality: Vec<u8>,
    pub fragment_charge: Vec<u8>,
    pub fragment_loss_type: Vec<u8>,
    pub fragment_number: Vec<u8>,
    pub fragment_position: Vec<u8>,
    pub fragment_type: Vec<u8>,
}

#[cfg(test)]
mod tests;
