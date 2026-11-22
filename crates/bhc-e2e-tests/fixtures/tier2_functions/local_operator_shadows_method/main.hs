-- A module's own top-level (<>) with Prelude's hidden, and a Semigroup
-- instance defined through it. The plain function must not dispatch through
-- the class (that made the instance call itself forever).
module Main where

import Prelude hiding ((<>))
import qualified Data.Semigroup as Semi ( Semigroup((<>)) )

data Doc = Leaf String | Cat Doc Doc deriving Show

instance Semi.Semigroup Doc where
  (<>) = (Main.<>)

(<>) :: Doc -> Doc -> Doc
p <> q = Cat p q

main :: IO ()
main = do
  print (Leaf "a" <> Leaf "b")
  print (Leaf "a" Semi.<> Leaf "b")
