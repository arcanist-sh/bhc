-- |
-- Module      : Data.Data.Rep
-- Description : Data.Data's representations of data types and constructors
-- License     : BSD-3-Clause
--
-- What @Data.Data@ exports besides the 'Data' class: 'DataType', 'Constr'
-- and their constructors and queries, as base defines them. bhc builds
-- @Data.Data@ into the compiler; an import of it also imports the names it
-- asks for from here (the companion imports of @bhc-lower@).
module Data.Data.Rep
  ( -- * Data types
    DataType
  , DataRep (..)
  , mkDataType
  , mkIntType
  , mkFloatType
  , mkCharType
  , mkNoRepType
  , dataTypeName
  , dataTypeRep
  , dataTypeConstrs
  , indexConstr
  , maxConstrIndex
  , isAlgType
  , isNorepType
    -- * Constructors
  , Constr
  , ConstrRep (..)
  , ConIndex
  , Fixity (..)
  , mkConstr
  , mkConstrTag
  , constrType
  , constrRep
  , constrFields
  , constrFixity
  , constrIndex
  , showConstr
  , readConstr
    -- * Casts
  , gcast1
  , gcast2
  ) where

-- | A data type's representation: its name and constructors.
data DataType = DataType
  { tycon :: String
  , datarep :: DataRep
  }

instance Show DataType where
  showsPrec d (DataType n r) =
    showParen (d > 10) (showString "DataType {tycon = " . shows n . showString ", datarep = " . shows r . showChar '}')

-- | The kinds of data type.
data DataRep
  = AlgRep [Constr]
  | IntRep
  | FloatRep
  | CharRep
  | NoRep
  deriving (Eq, Show)

-- | A constructor's index, from 1.
type ConIndex = Int

-- | A constructor's representation.
data Constr = Constr
  { conrep :: ConstrRep
  , constring :: String
  , confields :: [String]
  , confixity :: Fixity
  , datatype :: DataType
  }

instance Show Constr where
  show = constring

instance Eq Constr where
  c == c' = constrRep c == constrRep c'

-- | The kinds of constructor.
data ConstrRep
  = AlgConstr ConIndex
  | IntConstr Integer
  | FloatConstr Rational
  | CharConstr Char
  deriving (Eq, Show)

-- | Whether a constructor is written prefix or infix.
data Fixity = Prefix | Infix
  deriving (Eq, Show)

-- | An algebraic data type with the given constructors.
mkDataType :: String -> [Constr] -> DataType
mkDataType str cs = DataType str (AlgRep cs)

-- | A primitive type of integers.
mkIntType :: String -> DataType
mkIntType str = DataType str IntRep

-- | A primitive type of floating-point numbers.
mkFloatType :: String -> DataType
mkFloatType str = DataType str FloatRep

-- | A primitive type of characters.
mkCharType :: String -> DataType
mkCharType str = DataType str CharRep

-- | A type with no representation.
mkNoRepType :: String -> DataType
mkNoRepType str = DataType str NoRep

dataTypeName :: DataType -> String
dataTypeName = tycon

dataTypeRep :: DataType -> DataRep
dataTypeRep = datarep

-- | The constructors of an algebraic data type.
dataTypeConstrs :: DataType -> [Constr]
dataTypeConstrs dt = case datarep dt of
  AlgRep cons -> cons
  _ -> errorWithoutStackTrace ("Data.Data.dataTypeConstrs is not supported for " ++ dataTypeName dt)

-- | The constructor of the given index.
indexConstr :: DataType -> ConIndex -> Constr
indexConstr dt idx = dataTypeConstrs dt !! (idx - 1)

maxConstrIndex :: DataType -> ConIndex
maxConstrIndex dt = length (dataTypeConstrs dt)

isAlgType :: DataType -> Bool
isAlgType dt = case datarep dt of
  AlgRep _ -> True
  _ -> False

isNorepType :: DataType -> Bool
isNorepType dt = case datarep dt of
  NoRep -> True
  _ -> False

-- | A constructor of an algebraic data type, by name; its index is its
-- position among the data type's constructors.
mkConstr :: DataType -> String -> [String] -> Fixity -> Constr
mkConstr dt str fields fix = Constr (AlgConstr idx) str fields fix dt
  where
    idx = case [i | (c, i) <- zip (dataTypeConstrs dt) [1 ..], showConstr c == str] of
      (i : _) -> i
      [] -> errorWithoutStackTrace ("Data.Data.mkConstr: no constructor " ++ str)

-- | A constructor at an explicit index.
mkConstrTag :: DataType -> String -> Int -> [String] -> Fixity -> Constr
mkConstrTag dt str idx fields fix = Constr (AlgConstr idx) str fields fix dt

constrType :: Constr -> DataType
constrType = datatype

constrRep :: Constr -> ConstrRep
constrRep = conrep

constrFields :: Constr -> [String]
constrFields = confields

constrFixity :: Constr -> Fixity
constrFixity = confixity

-- | The index of an algebraic constructor.
constrIndex :: Constr -> ConIndex
constrIndex con = case constrRep con of
  AlgConstr idx -> idx
  _ -> errorWithoutStackTrace ("Data.Data.constrIndex is not supported for " ++ showConstr con)

showConstr :: Constr -> String
showConstr = constring

-- | The constructor of the data type with the given name.
readConstr :: DataType -> String -> Maybe Constr
readConstr dt str = case datarep dt of
  AlgRep cons -> case filter ((== str) . showConstr) cons of
    (c : _) -> Just c
    [] -> Nothing
  _ -> Nothing

-- | A cast through a unary type constructor. bhc has no 'Typeable'
-- evidence to compare the constructors with, so no cast is ever known to
-- succeed: the answer is 'Nothing', as from 'dataCast1''s default, and a
-- generic query extended with @ext1Q@ falls back to its default case.
gcast1 :: c (t a) -> Maybe (c (t' a))
gcast1 _ = Nothing

-- | 'gcast1' for a binary type constructor; likewise always 'Nothing'.
gcast2 :: c (t a b) -> Maybe (c (t' a b))
gcast2 _ = Nothing
