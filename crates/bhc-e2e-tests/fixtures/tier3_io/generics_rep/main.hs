-- GHC.Generics (spec/BHC-BRIEF-0010): a derived Rep with its metadata
-- (datatypeName, conName, conIsRecord, selName), a generic default through a
-- default method signature, and from/to round trips; sums and products
-- split as GHC splits them.
{-# LANGUAGE DeriveGeneric, TypeOperators, FlexibleContexts, DefaultSignatures #-}
import GHC.Generics

data Color = Red | Green | Blue deriving (Show, Generic)
data Pt = Pt { px :: Int, py :: Double } deriving (Show, Generic)
data Shape = Circle Double | Rect Int Int | Dot deriving (Show, Generic)
newtype Name = Name String deriving (Show, Generic)

-- A generic "describe": constructor and field names through the metadata.
class GDesc f where
  gdesc :: f p -> String
instance GDesc U1 where
  gdesc _ = ""
instance (GDesc f, GDesc g) => GDesc (f :+: g) where
  gdesc (L1 x) = gdesc x
  gdesc (R1 x) = gdesc x
instance (GDesc f, GDesc g) => GDesc (f :*: g) where
  gdesc (a :*: b) = gdesc a ++ "," ++ gdesc b
instance (Datatype d, GDesc f) => GDesc (M1 D d f) where
  gdesc m@(M1 x) = datatypeName m ++ "." ++ gdesc x
instance (Constructor c, GDesc f) => GDesc (M1 C c f) where
  gdesc m@(M1 x) = conName m ++ (if conIsRecord m then "{" else "(") ++ gdesc x ++ ")"
instance (Selector s, GDesc f) => GDesc (M1 S s f) where
  gdesc m@(M1 x) = selName m ++ "=" ++ gdesc x
-- A field's value is not shown: `show c` under a `Show c` context in a user
-- class's instance has no evidence of `c`'s type yet.
instance GDesc (K1 i c) where
  gdesc (K1 _) = "_"

describe :: (Generic a, GDesc (Rep a)) => a -> String
describe = gdesc . from

-- A generic default.
class GDef f where
  gdef :: f p
instance GDef U1 where
  gdef = U1
instance (GDef f, GDef g) => GDef (f :*: g) where
  gdef = gdef :*: gdef
instance GDef f => GDef (f :+: g) where
  gdef = L1 gdef
instance GDef f => GDef (M1 i c f) where
  gdef = M1 gdef
instance Def c => GDef (K1 i c) where
  gdef = K1 def

class Def a where
  def :: a
  default def :: (Generic a, GDef (Rep a)) => a
  def = to gdef
instance Def Int where def = 0
instance Def Double where def = 0.5
instance Def Pt
instance Def Shape
instance Def Color

main :: IO ()
main = do
  putStrLn (describe Blue)
  putStrLn (describe (Pt 3 4.5))
  putStrLn (describe (Rect 1 2))
  putStrLn (describe (Name "n"))
  print (def :: Pt)
  print (def :: Shape, def :: Color)
  print (to (from (Circle 2.5)) :: Shape, to (from Green) :: Color)
