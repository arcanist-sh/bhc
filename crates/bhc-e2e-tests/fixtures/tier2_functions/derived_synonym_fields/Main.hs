{-# LANGUAGE StandaloneDeriving #-}
module Main where

import qualified Data.Map as M

data Uniq = Num Int | Sym Char deriving (Show, Eq, Ord)

type Syn = Uniq
type Pair a = (a, Uniq)
type Name = String
type Table = M.Map Name Int
type Count = Int
type Opt a = Maybe a
type Deep = Syn

data Box = Box Syn Uniq (Pair Int) [Syn] deriving (Show, Eq, Ord)
data Rec = Rec { name :: Name, count :: Count, opt :: Opt Syn, table :: Table, deep :: Deep }
  deriving (Show, Eq)
newtype Wrap = Wrap Syn deriving (Show, Eq, Ord)
newtype WrapP a = WrapP (Pair a) deriving (Show, Eq)
data Par a = Par (Opt a) (Pair a) deriving (Show, Eq)
data Late = Late Syn

deriving instance Show Late
deriving instance Eq Late

main :: IO ()
main = do
  print (Box (Sym 'z') (Num 1) (1, Num 3) [Num 4])
  print (Box (Num 2) (Num 1) (1, Num 3) [Num 4] == Box (Num 2) (Num 1) (1, Num 3) [Num 4])
  print (compare (Box (Num 2) (Num 1) (1, Num 3) []) (Box (Num 2) (Num 1) (1, Num 4) []))
  let r = Rec { name = "n", count = 2, opt = Just (Sym 'q'), table = M.fromList [("k", 1)], deep = Num 9 }
  print r
  print (r == r, r { name = "m" } == r, r == r { name = 'n' : "" })
  print (Wrap (Sym 'w'), Wrap (Num 1) == Wrap (Num 1), Wrap (Num 1) < Wrap (Num 2))
  print (WrapP (1 :: Int, Num 2))
  print (Par (Just 'a') ('b', Sym 'c'), Par (Just (1 :: Int)) (2, Num 3) == Par (Just 1) (2, Num 3))
  print (Late (Num 5), Late (Num 5) == Late (Num 5))
