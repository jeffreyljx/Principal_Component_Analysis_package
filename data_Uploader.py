import csv
import json
import numpy as np

keywords4missing = {"NA", "na", "N/A", "n/a", "NaN", "nan", "", "null", "NULL", "None", "none"} #set of strings that count as missing values

class DataUploader: #class that loads, cleans, and converts a CSV or JSON file into a NumPy array
    def __init__(self): #initializes components of the array
        self._rows: list = [] # raw data: list of lists of strings
        self.column_headers: list = [] # column names matching current _rows
        self.data = None # final float NumPy array, set by get_data()

    def upload(self, filepath: str, header: bool = True, col_names: list = None, filetype: str = None): #type annotations 
        kind = filetype or ("json" if filepath.endswith(".json") else "csv") #ternary: pick filetype from extension.
        if kind == "csv":
            self._load_csv(filepath, header, col_names)
        elif kind == "json":
            self._load_json(filepath)
        else:
            raise ValueError(f"Unknown filetype '{filetype}'. Use 'csv' or 'json'.") #Fulfills Guardrail reqs.

    def _load_csv(self, filepath, header, col_names): #filepath: address of the file (e.g. "data/abalone.data"), header: a boolean determining whether the first line is column names, col_names: optional list of column names to use instead of those in the file.
        with open(filepath, newline="", encoding="utf-8") as f: #open file in read mode 
            reader = csv.reader(f)
            all_rows = [] #list comprehension to skip blank lines
            for row in reader:
                if row:
                    all_rows.append(row) #list of rows, which are lists of strings.

        if not all_rows: #GUARDRAIL: reader has no rows --> Val error!
            raise ValueError(f"CSV file '{filepath}' is empty") #raise terminates the code and sends error message

        if header: #header is a bool that probes the first row for column names.
            self.column_headers = all_rows[0]  #first row becomes column names
            self._rows = all_rows[1:]         #remaining rows are the data
        else:
            num_cols = len(all_rows[0])  #count num of cols from first data row
            if col_names:
                if len(col_names) != num_cols: #more column names/labels than we do have data cols --> error
                    raise ValueError(
                        f"col_names has {len(col_names)} entries but file has {num_cols} columns"
                    )
                self.column_headers = list(col_names) #copy the provided column names into a list
            else:
                self.column_headers = [f"col{i}" for i in range(num_cols)] #auto-generate names col0, col1, ... (list comprehension)
            self._rows = all_rows

    def _load_json(self, filepath):
        with open(filepath, encoding="utf-8") as f: #open JSON file
            raw = json.load(f) #parse JSON into a Python list of dicts (rows)

            """e.g. raw = [
                {"Age": 25, "Weight": 150, "Height": 68}, such that the keys are column names
                {"Age": 30, "Weight": 160, "Height": 70},
                {"Age": 22, "Weight": 140, "Height": 65} 
            ]"""

        if not (isinstance(raw, list) and raw and isinstance(raw[0], dict)): #check if raw is a list and its first row is a dict: anything false --> raises error
            raise ValueError("JSON must be a list of objects (one dict per data point)")

        self.column_headers = list(raw[0].keys())  #column names come from the keys of the first dict
        self._rows = []
        for item in raw: #loop over each row (dict) in the JSON
            row = []
            for colname in self.column_headers: #loop over each column name
                row.append(str(item.get(colname, ""))) #get the value for column colname from this row, use an empty string if it's missing, then convert it to a string
            """The second argument "" is a default — if the column k doesn't exist in that row, it returns an empty string instead of crashing"""
            self._rows.append(row)

    # Methods for cleaning

    def drop_columns(self, cols: list): #cols is a list of columns to remove, given as names ("Age") or positions (0)
        drop_indices = set() #will hold the position numbers of every column we want to delete
        for col in cols: #go through each column the user wants to drop
            if isinstance(col, int): #if the user gave a position number of a column to drop, use it directly
                drop_indices.add(col)
            elif isinstance(col, str): #if the user gave a name, look up its position number
                if col in self.column_headers:
                    drop_indices.add(self.column_headers.index(col)) #find the position number of the column with this name and add it to drop_indices
                else:
                    raise ValueError(f"Column '{col}' not found in {self.column_headers}") #GUARDRAIL: name doesn't exist
            else:
                raise TypeError(f"Column identifier must be str or int, got {type(col)}") #GUARDRAIL: wrong type given, tell them what type they gave

        #now we know which positions to delete -- build a list of positions to KEEP instead
        keep = [i for i in range(len(self.column_headers)) if i not in drop_indices] #append every position index that is NOT in drop_indices to the keep list
        self.column_headers = [self.column_headers[i] for i in keep] #rewrite and append column_headers of the kept positions
        self._rows = [[row[i] for i in keep] for row in self._rows] #for each row in _rows, rewrite and append only the values in kept positions

    def handle_missing(self): #removes any row that contains at least one missing value
        cleaned = []
        for row in self._rows:
            has_missing = False
            for v in row:
                if v.strip() in keywords4missing: #check if this cell is a missing value
                    has_missing = True
            if has_missing == False:
                cleaned.append(row) #only keep rows with no missing values
        self._rows = cleaned

    def select_numeric(self): #drops any column that contains non-numeric values
        if not self._rows: #GUARDRAIL: if not a list with values --> then error
            raise ValueError("No data available. Call upload() and cleaning methods first.")

        numberofcols = len(self.column_headers)
        numeric_mask = [True] * numberofcols #one True/False per column: True means "still looks numeric"

        for row in self._rows:
            for i, v in enumerate(row): #i is the column index, v is the cell value
                if v.strip() not in keywords4missing: #skip missing values, they don't tell us the column type
                    if not self._is_numeric(v): #if this cell cannot be converted to float
                        numeric_mask[i] = False  #...mark the whole column as non-numeric --> col ommited from final matrix (array)

        keep = [] #list of column indices to keep (numeric cols)
        for i in range(numberofcols):
            if numeric_mask[i]: #i.e. if column is still TRUE (numeric)
                keep.append(i)
        """So for instance in abalone, the sex (Male or Female) column would not go into data analysis"""

        #filter column_headers down to only the kept columns
        new_headers = []
        for i in keep:
            new_headers.append(self.column_headers[i])
        self.column_headers = new_headers 
        #update the self.column_headers to our newly assembled list of numeric cols.

        #Now do the same for every row: filter entries to only the kept columns
        new_rows = [] 
        for row in self._rows: #take rows, we now need to filter to only numeric cols.
            new_row = []
            for i in keep:
                new_row.append(row[i])
            new_rows.append(new_row) #newly assembled row has only numeric cols retained
        self._rows = new_rows #updare self._rows

    # Accessors

    def get_data(self): #converts cleaned string data --> NumPy array of floats and returns it
        if not self._rows: #GUARDRAIL: if self._rows empty
            raise ValueError("No data available. Call upload() and cleaning methods first.")
        all_float_rows = []
        for row in self._rows:
            float_row = [] #build row of floats
            for v in row:
                float_row.append(float(v)) #convert each string cell to a float
            all_float_rows.append(float_row) #append said row of floats to list of rows of floats
        self.data = np.array(all_float_rows) #convert list of lists into a 2D NumPy array, which is self.data
        return self.data #a NumPy array of floats ready for PCA

    def get_column_headers(self):
        return list(self.column_headers) #to be used when need to retrieve names of columns for visualization

    # Helpers: we will need these to create recentered data matrix B and covarariance matrix S in pca.py

    def _compute_col_means(self):
        n_cols = len(self.column_headers)
        totals: list[float] = [0.0] * n_cols  #running sum per column ([0.0] * 3   # → [0.0, 0.0, 0.0], so we'll accumulate sums for each category/column)
        counts: list[int] = [0] * n_cols    #number of valid (non-missing, numeric) values per column
        for row in self._rows:
            i = 0
            for v in row: #v is the cell value (already numeric after cleaning)
                """if v.strip() not in keywords4missing and self._is_numeric(v):"""
                totals[i] += float(v) #add this cell's value to the total for column i
                counts[i] += 1 #record that we saw one more value in column i
                i += 1 #move to the next column index
        means: list[float] = [] #list of float means for each column
        for i in range(n_cols):
            if counts[i] > 0: #i.e. any columns with >= 1 valid value
                means.append(totals[i] / counts[i]) #divide sum by count to get the average
            else:
                means.append(0.0) #GUARDRAIL: if no valid values in this column, default to 0 so that we don't have 0/0 underfined
        return means

    @staticmethod
    def _is_numeric(value: str) -> bool: #type annotation: takes str, returns bool
        try: #attempt conversion into float, if works --> numeric. Else, false.
            float(str(value).strip()) #attempt conversion; succeeds for ints, floats, scientific notation. More efficient than writing out all cases
            return True
        except (ValueError, TypeError):
            return False #won't crash entire program, instead tells program to not include it in Numpy Array

#Note that as always, values (e.g. x = 2) cannot be modified in functions and carried elsewhere, but lists and objects can be (passed by assignment/reference not value)


# =============================================================================
# DESIGN NOTES: Supporting two-file concatenation into one data matrix
# =============================================================================

# STEP 1: Load and clean each file independently using two DataUploader instances.
# Each file goes through upload() → handle_missing() → select_numeric() on its own,
# so that non-numeric or missing-value columns are dropped per-file before merging.
# The two files can be any mix of CSV and JSON — upload() already handles both.
"""
uploader1 = DataUploader()
uploader1.upload("file1.csv")
uploader1.handle_missing()
uploader1.select_numeric()

uploader2 = DataUploader()
uploader2.upload("file2.json")
uploader2.handle_missing()
uploader2.select_numeric()
"""

# STEP 2: Check that both files have the same number of rows before merging.
# Merging column-wise only makes sense if row i in file1 corresponds to row i in file2
# (i.e. they describe the same observations). A mismatch means the files are incompatible.
"""
if len(uploader1._rows) != len(uploader2._rows):
    raise ValueError(
        f"Cannot merge: file1 has {len(uploader1._rows)} rows but file2 has {len(uploader2._rows)} rows."
    )
"""

# STEP 3: Add a merge() method to DataUploader that absorbs another DataUploader's
# columns into itself. It appends the other's column_headers to its own, and for each
# row index it concatenates the two string rows side by side.
# After merge(), the single uploader holds all columns and get_data() returns the full matrix.
"""
def merge(self, other):
    # combine headers: [A, B] + [C, D] → [A, B, C, D]
    self.column_headers = self.column_headers + other.column_headers

    # combine rows side by side: ["1","2"] + ["3","4"] → ["1","2","3","4"]
    merged_rows = []
    for row_index in range(len(self._rows)):
        merged_row = self._rows[row_index] + other._rows[row_index]
        merged_rows.append(merged_row)
    self._rows = merged_rows
"""

# STEP 4: Call get_data() and get_column_headers() on the merged uploader as normal.
# The resulting X matrix has (numrow) rows and (numcol1 + numcol2) columns.
"""
uploader1.merge(uploader2)
X = uploader1.get_data()
column_headers = uploader1.get_column_headers()
"""
