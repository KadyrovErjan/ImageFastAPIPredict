from CNN.db.database import Base
from sqlalchemy import Text, Integer, String
from sqlalchemy.orm import Mapped, mapped_column


class Mnist(Base):
    __tablename__ = 'mnist'

    id: Mapped[int] = mapped_column(Integer, autoincrement=True, primary_key=True)
    image: Mapped[str] = mapped_column(Text())
    predict: Mapped[str] = mapped_column(String())

    def __repr__(self):
        return f'{self.id}'

class Fashion(Base):
    __tablename__ = 'fashion'

    id: Mapped[int] = mapped_column(Integer, autoincrement=True, primary_key=True)
    image: Mapped[str] = mapped_column(Text())
    predict: Mapped[str] = mapped_column(String())


    def __repr__(self):
        return f'{self.id}'

class CIFAR(Base):
    __tablename__ = 'cifar'

    id: Mapped[int] = mapped_column(Integer, autoincrement=True, primary_key=True)
    image: Mapped[str] = mapped_column(Text())
    predict: Mapped[str] = mapped_column(String())


    def __repr__(self):
        return f'{self.id}'
