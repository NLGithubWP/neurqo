SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2013-07-19 23:06:19'::timestamp AND p.PostTypeId=3 AND u.Views>=0;
