-- |
-- Module      : GHC.Stack.SrcLoc
-- Description : GHC.Stack's SrcLoc
-- License     : BSD-3-Clause
--
-- An import of @GHC.Stack@ also imports this (the companion imports of
-- @bhc-lower@). bhc's call stacks are empty, so no 'SrcLoc' is ever made
-- by the compiler; the type and its fields are here so code that reads
-- one (HUnit's failure locations) compiles.
module GHC.Stack.SrcLoc
  ( SrcLoc (..)
  ) where

-- | A source location: package, module and file, and the span's start and
-- end.
data SrcLoc = SrcLoc
  { srcLocPackage :: String
  , srcLocModule :: String
  , srcLocFile :: String
  , srcLocStartLine :: Int
  , srcLocStartCol :: Int
  , srcLocEndLine :: Int
  , srcLocEndCol :: Int
  }
  deriving (Eq, Show)
