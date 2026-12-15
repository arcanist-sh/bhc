-- `-- ^` doc comments between positional constructor fields.
module Main where

data V = V {-# UNPACK #-} !Int    -- ^ offset
           {-# UNPACK #-} !Int    -- ^ length
           String                 -- ^ name
  deriving Show

data W = W !Int  -- ^ one
           !Int  -- ^ two
  deriving Show

main :: IO ()
main = print (V 1 2 "x") >> print (W 3 4)
